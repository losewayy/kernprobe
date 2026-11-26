#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void vk_check(VkResult res, const char* msg) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (VkResult=" + std::to_string((int)res) + ")");
    }
}

std::vector<uint32_t> read_spv(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open SPIR-V file: " + p.string());
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> buf((sz + 3) / 4);
    f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)sz);
    return buf;
}

// Minimal NumPy v1.0/v2.0 float32 reader/writer for ExternalCliRunner tensor exchange
bool read_npy_f32(const std::string& path, std::vector<float>& out, std::vector<int64_t>& shape) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint8_t major = 0, minor = 0;
    f.read(reinterpret_cast<char*>(&major), 1);
    f.read(reinterpret_cast<char*>(&minor), 1);
    uint32_t header_len = 0;
    if (major == 1) {
        uint16_t h16 = 0;
        f.read(reinterpret_cast<char*>(&h16), 2);
        header_len = h16;
    } else {
        f.read(reinterpret_cast<char*>(&header_len), 4);
    }
    std::string header(header_len, '\0');
    f.read(header.data(), header_len);

    // Parse shape tuple: 'shape': (d0, d1, ...)
    size_t pos = header.find("'shape'");
    if (pos == std::string::npos) return false;
    size_t lp = header.find('(', pos);
    size_t rp = header.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) return false;
    std::string tup = header.substr(lp + 1, rp - lp - 1);
    std::stringstream ss(tup);
    std::string tok;
    int64_t total = 1;
    shape.clear();
    while (std::getline(ss, tok, ',')) {
        tok.erase(std::remove_if(tok.begin(), tok.end(), ::isspace), tok.end());
        if (!tok.empty()) {
            int64_t d = std::stoll(tok);
            shape.push_back(d);
            total *= d;
        }
    }
    out.resize((size_t)total);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(total * sizeof(float)));
    return (bool)f;
}

void write_npy_f32(const std::string& path, const std::vector<float>& data, const std::vector<int64_t>& shape) {
    std::ofstream f(path, std::ios::binary);
    std::ostringstream hdr;
    hdr << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        hdr << shape[i];
        if (shape.size() == 1 || i + 1 < shape.size()) hdr << ", ";
    }
    hdr << "), }";
    std::string h = hdr.str();
    while ((10 + h.size() + 1) % 64 != 0) h.push_back(' ');
    h.push_back('\n');
    f.write("\x93NUMPY", 6);
    uint8_t ver[2] = {1, 0};
    f.write(reinterpret_cast<const char*>(ver), 2);
    uint16_t hlen = (uint16_t)h.size();
    f.write(reinterpret_cast<const char*>(&hlen), 2);
    f.write(h.data(), (std::streamsize)h.size());
    f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(float)));
}

uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((props.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    throw std::runtime_error("No matching Vulkan memory type found");
}

struct PushConstants {
    uint32_t count;
    float scale;
    float bias;
};

} // namespace

int main(int argc, char** argv) {
    std::string input_path, output_path, json_path;
    int iters = 20;
    int dev_idx = -1;
    float scale = 2.0f;
    float bias = 1.0f;
    uint32_t fallback_n = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::stoi(argv[++i]));
        else if (a == "--device" && i + 1 < argc) dev_idx = std::stoi(argv[++i]);
        else if (a == "--scale" && i + 1 < argc) scale = std::stof(argv[++i]);
        else if (a == "--bias" && i + 1 < argc) bias = std::stof(argv[++i]);
        else if (a == "--n" && i + 1 < argc) fallback_n = (uint32_t)std::stoul(argv[++i]);
    }

    std::vector<float> h_in;
    std::vector<int64_t> shape;
    if (!input_path.empty()) {
        if (!read_npy_f32(input_path, h_in, shape)) {
            std::cerr << "Failed to read float32 npy: " << input_path << "\n";
            return 2;
        }
    } else {
        shape = {(int64_t)fallback_n};
        h_in.resize(fallback_n);
        for (uint32_t i = 0; i < fallback_n; ++i) h_in[i] = (float)(i % 17) * 0.25f;
    }

    uint32_t count = (uint32_t)h_in.size();
    VkDeviceSize buf_bytes = std::max<VkDeviceSize>(16, (VkDeviceSize)count * sizeof(float));

    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "kernprobe_vulkan_probe";
    app_info.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo inst_ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    inst_ci.pApplicationInfo = &app_info;
    VkInstance instance = VK_NULL_HANDLE;
    vk_check(vkCreateInstance(&inst_ci, nullptr, &instance), "vkCreateInstance");

    uint32_t pdev_count = 0;
    vkEnumeratePhysicalDevices(instance, &pdev_count, nullptr);
    if (pdev_count == 0) {
        std::cerr << "No Vulkan physical devices found\n";
        return 3;
    }
    std::vector<VkPhysicalDevice> pdevs(pdev_count);
    vkEnumeratePhysicalDevices(instance, &pdev_count, pdevs.data());

    uint32_t chosen = 0;
    if (dev_idx >= 0 && (uint32_t)dev_idx < pdev_count) {
        chosen = (uint32_t)dev_idx;
    } else {
        for (uint32_t i = 0; i < pdev_count; ++i) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(pdevs[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                chosen = i;
                break;
            }
        }
    }
    VkPhysicalDevice phys = pdevs[chosen];
    VkPhysicalDeviceProperties phys_props{};
    vkGetPhysicalDeviceProperties(phys, &phys_props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t compute_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
            compute_qf = i;
            break;
        }
    }
    if (compute_qf == UINT32_MAX) {
        std::cerr << "No compute queue with timestamp support\n";
        return 4;
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo q_ci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q_ci.queueFamilyIndex = compute_qf;
    q_ci.queueCount = 1;
    q_ci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dev_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &q_ci;
    VkDevice device = VK_NULL_HANDLE;
    vk_check(vkCreateDevice(phys, &dev_ci, nullptr, &device), "vkCreateDevice");

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, compute_qf, 0, &queue);

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    auto create_buf = [&](VkBuffer& buf, VkDeviceMemory& mem) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = buf_bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(device, &bci, nullptr, &buf), "vkCreateBuffer");
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_memory_type(
            mem_props, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vk_check(vkAllocateMemory(device, &mai, nullptr, &mem), "vkAllocateMemory");
        vk_check(vkBindBufferMemory(device, buf, mem, 0), "vkBindBufferMemory");
    };

    VkBuffer in_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE;
    VkDeviceMemory in_mem = VK_NULL_HANDLE, out_mem = VK_NULL_HANDLE;
    create_buf(in_buf, in_mem);
    create_buf(out_buf, out_mem);

    void* mapped_in = nullptr;
    vk_check(vkMapMemory(device, in_mem, 0, buf_bytes, 0, &mapped_in), "vkMapMemory in");
    std::memcpy(mapped_in, h_in.data(), count * sizeof(float));
    vkUnmapMemory(device, in_mem);

    std::filesystem::path exe_path = std::filesystem::path(argv[0]);
    std::filesystem::path spv_path = exe_path;
    spv_path.replace_extension(".spv");
    auto spv = read_spv(spv_path);

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    VkShaderModule shader = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(device, &smci, nullptr, &shader), "vkCreateShaderModule");

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = 2;
    dsl_ci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    vk_check(vkCreatePipelineLayout(device, &pl_ci, nullptr, &pipe_layout), "vkCreatePipelineLayout");

    VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, shader, "main", nullptr};
    cp_ci.layout = pipe_layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    vk_check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &pipeline), "vkCreateComputePipelines");

    VkDescriptorPoolSize pool_sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp_ci.maxSets = 1;
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes = &pool_sz;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorPool(device, &dp_ci, nullptr, &dpool), "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = dpool;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(device, &ds_ai, &dset), "vkAllocateDescriptorSets");

    VkDescriptorBufferInfo dbis[2] = {{in_buf, 0, buf_bytes}, {out_buf, 0, buf_bytes}};
    VkWriteDescriptorSet writes[2]{};
    for (int i = 0; i < 2; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
    }
    vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);

    VkQueryPoolCreateInfo qp_ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qp_ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qp_ci.queryCount = 2;
    VkQueryPool qpool = VK_NULL_HANDLE;
    vk_check(vkCreateQueryPool(device, &qp_ci, nullptr, &qpool), "vkCreateQueryPool");

    VkCommandPoolCreateInfo cpool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpool_ci.queueFamilyIndex = compute_qf;
    cpool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool = VK_NULL_HANDLE;
    vk_check(vkCreateCommandPool(device, &cpool_ci, nullptr, &cpool), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cb_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cb_ai.commandPool = cpool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device, &cb_ai, &cmd), "vkAllocateCommandBuffers");

    PushConstants pc{count, scale, bias};
    uint32_t groups = std::max<uint32_t>(1, (count + 255) / 256);

    std::vector<std::pair<uint64_t, uint64_t>> ticks;
    for (int it = 0; it < iters + 3; ++it) {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        vkCmdDispatch(cmd, groups, 1, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");

        uint64_t ts[2] = {0, 0};
        vk_check(vkGetQueryPoolResults(device, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
        if (it >= 3) {
            ticks.push_back({ts[0], ts[1]});
        }
    }

    std::vector<float> h_out(count);
    void* mapped_out = nullptr;
    vk_check(vkMapMemory(device, out_mem, 0, buf_bytes, 0, &mapped_out), "vkMapMemory out");
    std::memcpy(h_out.data(), mapped_out, count * sizeof(float));
    vkUnmapMemory(device, out_mem);

    if (!output_path.empty()) {
        write_npy_f32(output_path, h_out, shape);
    }

    std::ostringstream js;
    js << "{\n";
    js << "  \"device_name\": \"" << phys_props.deviceName << "\",\n";
    js << "  \"timestamp_period_ns\": " << phys_props.limits.timestampPeriod << ",\n";
    js << "  \"timestamps_ticks\": [";
    for (size_t i = 0; i < ticks.size(); ++i) {
        if (i) js << ", ";
        js << "[" << ticks[i].first << ", " << ticks[i].second << "]";
    }
    js << "]\n}\n";

    if (!json_path.empty()) {
        std::ofstream jf(json_path);
        jf << js.str();
    } else {
        std::cout << js.str();
    }

    vkDestroyCommandPool(device, cpool, nullptr);
    vkDestroyQueryPool(device, qpool, nullptr);
    vkDestroyDescriptorPool(device, dpool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipe_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyShaderModule(device, shader, nullptr);
    vkDestroyBuffer(device, in_buf, nullptr);
    vkDestroyBuffer(device, out_buf, nullptr);
    vkFreeMemory(device, in_mem, nullptr);
    vkFreeMemory(device, out_mem, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
