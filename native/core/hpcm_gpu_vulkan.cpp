// Hyper-Optimized Zero-Bloat Vulkan 1.3 Cooperative Matrix GPU Engine for LIC-HPCM v2.5+.
// Unlocks native hardware matrix engines across ALL major non-CUDA & CUDA GPUs with ZERO external DLLs:
//   - Intel Arc Xe / Xe2 XMX (Lunar Lake Arc 140V/130V, Battlemage B580, Alchemist A770/A750): 8x16x32 S8->S32 DPAS
//   - AMD Radeon RDNA 3 / 3.5 / 4 WMMA (RX 7000/9000, Radeon 780M/880M/890M iGPUs):           16x16x16 S8->S32 WMMA
//   - NVIDIA Turing / Ampere / Ada / Blackwell Tensor Cores (secondary / validation):         16x16x32 S8->S32 MMA
// Dynamically loads system vulkan-1.dll at runtime (cleanly falls back to D3D12/CPU if unavailable).
// Uses standard StorageBuffer SSBOs via VK_KHR_push_descriptor (zero descriptor pools, full L1+L3 cache speed,
// hardware-coherent barriers, and 100% BIT-EXACT deterministic entropy parity with CUDA/D3D12/CPU!).
#define NOMINMAX
#pragma fp_contract(off)

#include "../include/hpcm_engine.h"
#include "../include/hpcm_profile.h"
#include "shaders/hpcm_shaders_spv.h"

#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace hpcm {

namespace {

// ============================================================================
// Self-Contained Vulkan 1.3 + VK_KHR_cooperative_matrix + VK_KHR_push_descriptor ABI (Zero SDK!)
// ============================================================================
#define VK_CALL __stdcall

using VkFlags      = uint32_t;
using VkBool32     = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult     = int32_t;

static constexpr VkResult     VK_SUCCESS    = 0;
static constexpr VkBool32     VK_TRUE       = 1;
static constexpr VkBool32     VK_FALSE      = 0;
static constexpr VkDeviceSize VK_WHOLE_SIZE = ~0ULL;

struct VkInstance_T;       using VkInstance       = VkInstance_T*;
struct VkPhysicalDevice_T; using VkPhysicalDevice = VkPhysicalDevice_T*;
struct VkDevice_T;         using VkDevice         = VkDevice_T*;
struct VkQueue_T;          using VkQueue          = VkQueue_T*;
struct VkCommandBuffer_T;  using VkCommandBuffer  = VkCommandBuffer_T*;

using VkBuffer              = uint64_t;
using VkDeviceMemory        = uint64_t;
using VkCommandPool         = uint64_t;
using VkFence               = uint64_t;
using VkShaderModule        = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkDescriptorSet       = uint64_t;
using VkPipelineLayout      = uint64_t;
using VkPipeline            = uint64_t;
using VkPipelineCache       = uint64_t;

static constexpr uint32_t VK_MAKE_API_VERSION(uint32_t var, uint32_t maj, uint32_t min, uint32_t pat) {
    return (var << 29) | (maj << 22) | (min << 12) | pat;
}
static constexpr uint32_t VK_API_1_2 = VK_MAKE_API_VERSION(0, 1, 2, 0);
static constexpr uint32_t VK_API_1_3 = VK_MAKE_API_VERSION(0, 1, 3, 0);
static constexpr uint32_t VK_API_1_4 = VK_MAKE_API_VERSION(0, 1, 4, 0);

// Structure types
static constexpr uint32_t VK_STYPE_APPLICATION_INFO                                  = 0;
static constexpr uint32_t VK_STYPE_INSTANCE_CREATE_INFO                              = 1;
static constexpr uint32_t VK_STYPE_DEVICE_QUEUE_CREATE_INFO                          = 2;
static constexpr uint32_t VK_STYPE_DEVICE_CREATE_INFO                                = 3;
static constexpr uint32_t VK_STYPE_SUBMIT_INFO                                       = 4;
static constexpr uint32_t VK_STYPE_MEMORY_ALLOCATE_INFO                              = 5;
static constexpr uint32_t VK_STYPE_FENCE_CREATE_INFO                                 = 8;
static constexpr uint32_t VK_STYPE_BUFFER_CREATE_INFO                                = 12;
static constexpr uint32_t VK_STYPE_SHADER_MODULE_CREATE_INFO                         = 16;
static constexpr uint32_t VK_STYPE_PIPELINE_CACHE_CREATE_INFO                        = 17;
static constexpr uint32_t VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO                 = 18;
static constexpr uint32_t VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO                      = 29;
static constexpr uint32_t VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO                       = 30;
static constexpr uint32_t VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO                 = 32;
static constexpr uint32_t VK_STYPE_WRITE_DESCRIPTOR_SET                              = 35;
static constexpr uint32_t VK_STYPE_COMMAND_POOL_CREATE_INFO                          = 39;
static constexpr uint32_t VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO                      = 40;
static constexpr uint32_t VK_STYPE_COMMAND_BUFFER_BEGIN_INFO                         = 42;
static constexpr uint32_t VK_STYPE_MEMORY_BARRIER                                    = 46;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_FEATURES_2                        = 1000059000;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_PROPERTIES_2                      = 1000059001;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES      = 1000082000;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES               = 1000094000;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES             = 1000177000;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES      = 1000211000;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES  = 1000225000;
static constexpr uint32_t VK_STYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CI   = 1000225001;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES    = 1000225002;
static constexpr uint32_t VK_STYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR   = 1000506000;
static constexpr uint32_t VK_STYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR                 = 1000506001;

// Bitflags & enums
static constexpr VkFlags  VK_QUEUE_COMPUTE_BIT                                  = 0x00000002u;
static constexpr VkFlags  VK_QUEUE_GRAPHICS_BIT                                 = 0x00000001u;
static constexpr VkFlags  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT                   = 0x00000001u;
static constexpr VkFlags  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT                   = 0x00000002u;
static constexpr VkFlags  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT                  = 0x00000004u;
static constexpr VkFlags  VK_MEMORY_PROPERTY_HOST_CACHED_BIT                    = 0x00000008u;
static constexpr VkFlags  VK_BUFFER_USAGE_TRANSFER_SRC_BIT                      = 0x00000001u;
static constexpr VkFlags  VK_BUFFER_USAGE_TRANSFER_DST_BIT                      = 0x00000002u;
static constexpr VkFlags  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT                    = 0x00000020u;
static constexpr VkFlags  VK_SHADER_STAGE_COMPUTE_BIT                           = 0x00000020u;
static constexpr VkFlags  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT                  = 0x00000800u;
static constexpr VkFlags  VK_PIPELINE_STAGE_TRANSFER_BIT                        = 0x00001000u;
static constexpr VkFlags  VK_PIPELINE_STAGE_HOST_BIT                            = 0x00004000u;
static constexpr VkFlags  VK_ACCESS_SHADER_READ_BIT                             = 0x00000020u;
static constexpr VkFlags  VK_ACCESS_SHADER_WRITE_BIT                            = 0x00000040u;
static constexpr VkFlags  VK_ACCESS_TRANSFER_READ_BIT                           = 0x00000800u;
static constexpr VkFlags  VK_ACCESS_TRANSFER_WRITE_BIT                          = 0x00001000u;
static constexpr VkFlags  VK_ACCESS_HOST_READ_BIT                               = 0x00002000u;
static constexpr VkFlags  VK_COMMAND_POOL_CREATE_TRANSIENT_BIT                  = 0x00000001u;
static constexpr VkFlags  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT           = 0x00000001u;
static constexpr VkFlags  VK_PIPELINE_STAGE_REQ_FULL_SUBGROUPS_BIT              = 0x00000002u;
static constexpr VkFlags  VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT   = 0x00000001u;
static constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER                     = 7u;
static constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE                        = 1u;
static constexpr uint32_t VK_COMPONENT_TYPE_SINT8_KHR                           = 7u;
static constexpr uint32_t VK_COMPONENT_TYPE_SINT32_KHR                          = 9u;
static constexpr uint32_t VK_SCOPE_SUBGROUP_KHR                                 = 3u;
static constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU                = 1u;
static constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU                  = 2u;

struct VkApplicationInfo {
    uint32_t sType; const void* pNext;
    const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName;      uint32_t engineVersion;
    uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;     const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
};
struct VkExtensionProperties { char extensionName[256]; uint32_t specVersion; };
struct VkPhysicalDeviceProperties {
    uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t limitsAndSparse[544];
};
struct VkPhysicalDeviceProperties2 {
    uint32_t sType; void* pNext;
    VkPhysicalDeviceProperties properties;
};
struct VkPhysicalDeviceSubgroupProperties {
    uint32_t sType; void* pNext;
    uint32_t subgroupSize, supportedStages, supportedOperations;
    VkBool32 quadOperationsInAllStages;
};
struct VkPhysicalDeviceSubgroupSizeControlProperties {
    uint32_t sType; void* pNext;
    uint32_t minSubgroupSize, maxSubgroupSize, maxComputeWorkgroupSubgroups, requiredSubgroupSizeStages;
};
struct VkCooperativeMatrixPropertiesKHR {
    uint32_t sType; void* pNext;
    uint32_t MSize, NSize, KSize;
    uint32_t AType, BType, CType, ResultType;
    VkBool32 saturatingAccumulation;
    uint32_t scope;
};
struct VkPhysicalDeviceFeatures { VkBool32 f[55]; };
struct VkPhysicalDeviceFeatures2 { uint32_t sType; void* pNext; VkPhysicalDeviceFeatures features; };
struct VkPhysicalDevice8BitStorageFeatures { uint32_t sType; void* pNext; VkBool32 sb8, usb8, pc8; };
struct VkPhysicalDeviceShaderFloat16Int8Features { uint32_t sType; void* pNext; VkBool32 shaderFloat16, shaderInt8; };
struct VkPhysicalDeviceVulkanMemoryModelFeatures { uint32_t sType; void* pNext; VkBool32 vmm, vmmDevScope, vmmChains; };
struct VkPhysicalDeviceSubgroupSizeControlFeatures { uint32_t sType; void* pNext; VkBool32 subgroupSizeControl, computeFullSubgroups; };
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR { uint32_t sType; void* pNext; VkBool32 cooperativeMatrix, robustBufferAccess; };

struct VkQueueFamilyProperties {
    VkFlags queueFlags; uint32_t queueCount, timestampValidBits;
    uint32_t minImgW, minImgH, minImgD;
};
struct VkDeviceQueueCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex, queueCount;
    const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueCreateInfoCount;  const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;     const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};
struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
};
struct VkBufferCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkDeviceSize size; VkFlags usage;
    uint32_t sharingMode, queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements { VkDeviceSize size, alignment; uint32_t memoryTypeBits; };
struct VkMemoryAllocateInfo { uint32_t sType; const void* pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex; };
struct VkBufferCopy { VkDeviceSize srcOffset, dstOffset, size; };
struct VkCommandPoolCreateInfo { uint32_t sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; };
struct VkCommandBufferAllocateInfo { uint32_t sType; const void* pNext; VkCommandPool commandPool; uint32_t level, commandBufferCount; };
struct VkCommandBufferBeginInfo { uint32_t sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo; };
struct VkFenceCreateInfo { uint32_t sType; const void* pNext; VkFlags flags; };
struct VkSubmitInfo {
    uint32_t sType; const void* pNext;
    uint32_t waitSemaphoreCount;   const uint64_t* pWaitSemaphores; const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;   const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const uint64_t* pSignalSemaphores;
};
struct VkMemoryBarrier { uint32_t sType; const void* pNext; VkFlags srcAccessMask, dstAccessMask; };
struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags  stageFlags;
    const uint64_t* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkDescriptorBufferInfo {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};
struct VkWriteDescriptorSet {
    uint32_t sType; const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const uint64_t* pTexelBufferView;
};
struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset, size; };
struct VkPipelineLayoutCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
};
struct VkShaderModuleCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    size_t codeSize; const uint32_t* pCode;
};
struct VkPipelineCacheCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    size_t initialDataSize; const void* pInitialData;
};
struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    uint32_t sType; void* pNext; uint32_t requiredSubgroupSize;
};
struct VkPipelineShaderStageCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkFlags stage; VkShaderModule module; const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle; int32_t basePipelineIndex;
};

using PFN_vkGetInstanceProcAddr = void*(VK_CALL*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr   = void*(VK_CALL*)(VkDevice, const char*);

struct VkApi {
    HMODULE dll = nullptr;
    PFN_vkGetInstanceProcAddr getInstProc = nullptr;
    PFN_vkGetDeviceProcAddr   getDevProc  = nullptr;

    VkResult (VK_CALL* CreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
    void     (VK_CALL* DestroyInstance)(VkInstance, const void*) = nullptr;
    VkResult (VK_CALL* EnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
    void     (VK_CALL* GetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*) = nullptr;
    void     (VK_CALL* GetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*) = nullptr;
    void     (VK_CALL* GetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*) = nullptr;
    void     (VK_CALL* GetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
    void     (VK_CALL* GetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
    VkResult (VK_CALL* EnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*) = nullptr;
    VkResult (VK_CALL* GetPhysicalDeviceCooperativeMatrixPropertiesKHR)(VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*) = nullptr;
    VkResult (VK_CALL* CreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;

    // Device-level functions
    void     (VK_CALL* DestroyDevice)(VkDevice, const void*) = nullptr;
    void     (VK_CALL* GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
    VkResult (VK_CALL* QueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
    VkResult (VK_CALL* QueueWaitIdle)(VkQueue) = nullptr;
    VkResult (VK_CALL* CreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void     (VK_CALL* DestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
    void     (VK_CALL* GetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    VkResult (VK_CALL* AllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void     (VK_CALL* FreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    VkResult (VK_CALL* BindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
    VkResult (VK_CALL* MapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
    void     (VK_CALL* UnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
    VkResult (VK_CALL* CreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
    void     (VK_CALL* DestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
    VkResult (VK_CALL* ResetCommandPool)(VkDevice, VkCommandPool, VkFlags) = nullptr;
    VkResult (VK_CALL* AllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
    VkResult (VK_CALL* BeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
    VkResult (VK_CALL* EndCommandBuffer)(VkCommandBuffer) = nullptr;
    VkResult (VK_CALL* CreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*) = nullptr;
    void     (VK_CALL* DestroyFence)(VkDevice, VkFence, const void*) = nullptr;
    VkResult (VK_CALL* WaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) = nullptr;
    VkResult (VK_CALL* ResetFences)(VkDevice, uint32_t, const VkFence*) = nullptr;
    VkResult (VK_CALL* CreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
    void     (VK_CALL* DestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
    VkResult (VK_CALL* CreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
    void     (VK_CALL* DestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    VkResult (VK_CALL* CreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
    void     (VK_CALL* DestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    VkResult (VK_CALL* CreatePipelineCache)(VkDevice, const VkPipelineCacheCreateInfo*, const void*, VkPipelineCache*) = nullptr;
    void     (VK_CALL* DestroyPipelineCache)(VkDevice, VkPipelineCache, const void*) = nullptr;
    VkResult (VK_CALL* GetPipelineCacheData)(VkDevice, VkPipelineCache, size_t*, void*) = nullptr;
    VkResult (VK_CALL* CreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
    void     (VK_CALL* DestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
    void     (VK_CALL* CmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
    void     (VK_CALL* CmdPushDescriptorSetKHR)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkWriteDescriptorSet*) = nullptr;
    void     (VK_CALL* CmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) = nullptr;
    void     (VK_CALL* CmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void     (VK_CALL* CmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) = nullptr;
    void     (VK_CALL* CmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*) = nullptr;

    bool load_base() {
        dll = LoadLibraryA("vulkan-1.dll");
        if (!dll) return false;
        getInstProc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
        if (!getInstProc) return false;
        CreateInstance = reinterpret_cast<decltype(CreateInstance)>(getInstProc(nullptr, "vkCreateInstance"));
        return CreateInstance != nullptr;
    }

    template <typename T>
    bool load_i(VkInstance inst, T& fn, const char* name) {
        fn = reinterpret_cast<T>(getInstProc(inst, name));
        return fn != nullptr;
    }
    template <typename T>
    bool load_d(VkDevice dev, T& fn, const char* name) {
        fn = reinterpret_cast<T>(getDevProc(dev, name));
        return fn != nullptr;
    }

    bool load_instance_fns(VkInstance inst) {
        bool ok =
            load_i(inst, DestroyInstance, "vkDestroyInstance") &&
            load_i(inst, EnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") &&
            load_i(inst, GetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties") &&
            load_i(inst, GetPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2") &&
            load_i(inst, GetPhysicalDeviceFeatures2, "vkGetPhysicalDeviceFeatures2") &&
            load_i(inst, GetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") &&
            load_i(inst, GetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties") &&
            load_i(inst, EnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties") &&
            load_i(inst, CreateDevice, "vkCreateDevice") &&
            load_i(inst, getDevProc, "vkGetDeviceProcAddr");
        load_i(inst, GetPhysicalDeviceCooperativeMatrixPropertiesKHR, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        return ok && GetPhysicalDeviceCooperativeMatrixPropertiesKHR != nullptr;
    }

    bool load_device_fns(VkDevice dev) {
        bool ok =
            load_d(dev, DestroyDevice, "vkDestroyDevice") &&
            load_d(dev, GetDeviceQueue, "vkGetDeviceQueue") &&
            load_d(dev, QueueSubmit, "vkQueueSubmit") &&
            load_d(dev, QueueWaitIdle, "vkQueueWaitIdle") &&
            load_d(dev, CreateBuffer, "vkCreateBuffer") &&
            load_d(dev, DestroyBuffer, "vkDestroyBuffer") &&
            load_d(dev, GetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") &&
            load_d(dev, AllocateMemory, "vkAllocateMemory") &&
            load_d(dev, FreeMemory, "vkFreeMemory") &&
            load_d(dev, BindBufferMemory, "vkBindBufferMemory") &&
            load_d(dev, MapMemory, "vkMapMemory") &&
            load_d(dev, UnmapMemory, "vkUnmapMemory") &&
            load_d(dev, CreateCommandPool, "vkCreateCommandPool") &&
            load_d(dev, DestroyCommandPool, "vkDestroyCommandPool") &&
            load_d(dev, ResetCommandPool, "vkResetCommandPool") &&
            load_d(dev, AllocateCommandBuffers, "vkAllocateCommandBuffers") &&
            load_d(dev, BeginCommandBuffer, "vkBeginCommandBuffer") &&
            load_d(dev, EndCommandBuffer, "vkEndCommandBuffer") &&
            load_d(dev, CreateFence, "vkCreateFence") &&
            load_d(dev, DestroyFence, "vkDestroyFence") &&
            load_d(dev, WaitForFences, "vkWaitForFences") &&
            load_d(dev, ResetFences, "vkResetFences") &&
            load_d(dev, CreateShaderModule, "vkCreateShaderModule") &&
            load_d(dev, DestroyShaderModule, "vkDestroyShaderModule") &&
            load_d(dev, CreateDescriptorSetLayout, "vkCreateDescriptorSetLayout") &&
            load_d(dev, DestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout") &&
            load_d(dev, CreatePipelineLayout, "vkCreatePipelineLayout") &&
            load_d(dev, DestroyPipelineLayout, "vkDestroyPipelineLayout") &&
            load_d(dev, CreatePipelineCache, "vkCreatePipelineCache") &&
            load_d(dev, DestroyPipelineCache, "vkDestroyPipelineCache") &&
            load_d(dev, GetPipelineCacheData, "vkGetPipelineCacheData") &&
            load_d(dev, CreateComputePipelines, "vkCreateComputePipelines") &&
            load_d(dev, DestroyPipeline, "vkDestroyPipeline") &&
            load_d(dev, CmdBindPipeline, "vkCmdBindPipeline") &&
            load_d(dev, CmdPushConstants, "vkCmdPushConstants") &&
            load_d(dev, CmdDispatch, "vkCmdDispatch") &&
            load_d(dev, CmdCopyBuffer, "vkCmdCopyBuffer") &&
            load_d(dev, CmdPipelineBarrier, "vkCmdPipelineBarrier");
        if (!load_d(dev, CmdPushDescriptorSetKHR, "vkCmdPushDescriptorSetKHR")) {
            ok = ok && load_d(dev, CmdPushDescriptorSetKHR, "vkCmdPushDescriptorSet");
        }
        return ok;
    }
};

static inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }
static inline int32_t round_even_i32(float x) { return _mm_cvtss_si32(_mm_set_ss(x)); }

struct VkGpuBuf {
    VkBuffer       buf = 0;
    VkDeviceMemory mem = 0;
    uint64_t       bytes = 0;
    uint8_t*       mapped = nullptr;
};

struct VkBufView {
    VkBuffer buf = 0;
    uint64_t off = 0;
    uint64_t sz  = VK_WHOLE_SIZE;
    bool valid() const { return buf != 0; }
};

static inline VkBufView view_of(const VkGpuBuf& b, uint64_t off = 0) {
    return {b.buf, off, b.bytes - off};
}

struct VkQLinear {
    uint32_t N = 0, K = 0;
    VkBufView w, s, ws, b;
};
struct VkPConvRB { uint32_t C = 0, N1 = 0; VkQLinear pconv, c1, c2; };
struct VkDWConvRB { uint32_t C = 0; VkBufView dw_w, dw_b; VkQLinear c1, c2; };
struct VkCrossAttn { uint32_t C = 640, ws = 8, heads = 32; VkQLinear q, k, v, o; };

enum class CoopShape { NONE, XMX_8x16x32, WMMA_16x16x16, MMA_16x16x32 };

// Compact push-constant structs (zero 64-bit pointers — all <= 32 bytes!)
struct PCGemm     { uint32_t M, N, K4, flags, outStride, outOffset; };
struct PCQuant    { uint32_t M, K_in, K_pad4, isFp16; };
struct PCIm2Col   { uint32_t H, W, C, N1, K_pad4, y0, rows, isFp16; };
struct PCMerge    { uint32_t M, C, N1, isFp16, offN1, offX; };
struct PCPack2    { uint32_t H, W, C, isFp16; };
struct PCUnpack2  { uint32_t H, W, C, isFp16; };
struct PCCat960   { uint32_t M; };
struct PCDW960    { uint32_t H, W; };
struct PCConv4    { uint32_t w, h, stride, Wp, Hp, pad_l, pad_t; };
struct PCDeconv4  { uint32_t H, W_in, orig_w, orig_h, pad_l, pad_t, output_bgra; };
struct PCAttn     { uint32_t H, W, C, win, heads, invSqrtBits; };
struct PCExt      { uint32_t Hy, Wy; };
struct PCEncStep  { uint32_t H, W, mode, step, outOff; };
struct PCStep     { uint32_t H, W, mode, step; };
struct PCZero     { uint32_t num_u4; };

class HpcmGpuVulkanBackend final : public HpcmBackend {
public:
    explicit HpcmGpuVulkanBackend(const HpcmModel& model) : m_(model) {}

    ~HpcmGpuVulkanBackend() override {
        if (dev_) {
            if (queue_) vk_.QueueWaitIdle(queue_);
            destroy_retired();
            auto destroy_buf = [&](VkGpuBuf& b) {
                if (b.mapped && b.mem) { vk_.UnmapMemory(dev_, b.mem); b.mapped = nullptr; }
                if (b.buf) { vk_.DestroyBuffer(dev_, b.buf, nullptr); b.buf = 0; }
                if (b.mem) { vk_.FreeMemory(dev_, b.mem, nullptr); b.mem = 0; }
                b.bytes = 0;
            };
            destroy_buf(weight_buf_);
            destroy_buf(staging_up_); destroy_buf(staging_rb_);
            destroy_buf(q_i8_buf_);   destroy_buf(q_sc_buf_);  destroy_buf(q_mn_buf_);
            destroy_buf(pack_buf_);   destroy_buf(tmp_n1_buf_); destroy_buf(tmp2_buf_);
            destroy_buf(rgb_in_buf_); destroy_buf(rgba_out_buf_);
            destroy_buf(buf_a_);      destroy_buf(buf_b_);     destroy_buf(y_gpu_);
            destroy_buf(y_s2_g_);     destroy_buf(y_s1_g_);    destroy_buf(common_g_);
            destroy_buf(attn_q_);     destroy_buf(attn_k_);    destroy_buf(attn_v_);    destroy_buf(attn_o_);
            destroy_buf(ctx_next_g_); destroy_buf(ctx_out_g_); destroy_buf(ctx_new_g_);
            destroy_buf(yhat_g_);     destroy_buf(yhat_s1_g_); destroy_buf(yhat_s2_g_);
            destroy_buf(enc_yq_g_);   destroy_buf(enc_sidx_g_); destroy_buf(dec_sidx_g_); destroy_buf(dec_yq_g_);

            for (VkPipeline p : all_pipelines_) {
                if (p) vk_.DestroyPipeline(dev_, p, nullptr);
            }
            if (pipe_cache_)  vk_.DestroyPipelineCache(dev_, pipe_cache_, nullptr);
            if (pipe_layout_) vk_.DestroyPipelineLayout(dev_, pipe_layout_, nullptr);
            if (desc_layout_) vk_.DestroyDescriptorSetLayout(dev_, desc_layout_, nullptr);
            for (int i = 0; i < 2; ++i) {
                if (fence_[i]) vk_.DestroyFence(dev_, fence_[i], nullptr);
                if (pool_[i])  vk_.DestroyCommandPool(dev_, pool_[i], nullptr);
            }
            vk_.DestroyDevice(dev_, nullptr);
            dev_ = nullptr;
        }
        if (inst_) { vk_.DestroyInstance(inst_, nullptr); inst_ = nullptr; }
        if (vk_.dll) { FreeLibrary(vk_.dll); vk_.dll = nullptr; }
    }

    bool init(std::string& err) {
        if (!vk_.load_base()) { err = "vulkan-1.dll not available"; return false; }

        VkApplicationInfo ai = {VK_STYPE_APPLICATION_INFO, nullptr, "hpcm", 1, "hpcm", 1, VK_API_1_3};
        VkInstanceCreateInfo ici = {VK_STYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
        if (vk_.CreateInstance(&ici, nullptr, &inst_) != VK_SUCCESS || !inst_) {
            err = "vkCreateInstance(1.3) failed";
            return false;
        }
        if (!vk_.load_instance_fns(inst_)) {
            err = "Vulkan 1.3 / VK_KHR_cooperative_matrix instance functions missing";
            return false;
        }

        uint32_t pd_cnt = 0;
        if (vk_.EnumeratePhysicalDevices(inst_, &pd_cnt, nullptr) != VK_SUCCESS || pd_cnt == 0) {
            err = "No Vulkan physical devices found"; return false;
        }
        std::vector<VkPhysicalDevice> pds(pd_cnt);
        vk_.EnumeratePhysicalDevices(inst_, &pd_cnt, pds.data());

        // Select best GPU supporting VK_KHR_cooperative_matrix (S8xS8->S32) + VK_KHR_push_descriptor
        struct Cand {
            VkPhysicalDevice pd = nullptr;
            uint32_t qfam = 0;
            CoopShape shape = CoopShape::NONE;
            uint32_t apiVer = 0, devType = 0, vendorId = 0;
            uint32_t sgSize = 32, minSg = 32, maxSg = 32, reqSgStages = 0;
            bool fullSg = false, hasExtSgCtrl = false, hasPushDescExt = false;
            std::string name;
            int score = -1;
        };
        Cand best;

        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceSubgroupSizeControlProperties sgCtrlProps = {VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, nullptr};
            VkPhysicalDeviceSubgroupProperties sgProps = {VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &sgCtrlProps};
            VkPhysicalDeviceProperties2 p2 = {VK_STYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sgProps};
            vk_.GetPhysicalDeviceProperties2(pd, &p2);
            if (p2.properties.apiVersion < VK_API_1_2) continue;

            uint32_t ext_cnt = 0;
            vk_.EnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, nullptr);
            std::vector<VkExtensionProperties> exts(ext_cnt);
            vk_.EnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, exts.data());
            bool has_coop = false, has_sgctrl_ext = false, has_push_desc = false;
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, "VK_KHR_cooperative_matrix") == 0) has_coop = true;
                if (std::strcmp(e.extensionName, "VK_EXT_subgroup_size_control") == 0) has_sgctrl_ext = true;
                if (std::strcmp(e.extensionName, "VK_KHR_push_descriptor") == 0) has_push_desc = true;
            }
            if (!has_coop) continue;
            if (!has_push_desc && p2.properties.apiVersion < VK_API_1_4) continue;

            VkPhysicalDeviceCooperativeMatrixFeaturesKHR fCoop = {VK_STYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, nullptr};
            VkPhysicalDeviceSubgroupSizeControlFeatures  fSg   = {VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, &fCoop};
            VkPhysicalDeviceVulkanMemoryModelFeatures    fVmm  = {VK_STYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, &fSg};
            VkPhysicalDeviceShaderFloat16Int8Features    fF16  = {VK_STYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &fVmm};
            VkPhysicalDevice8BitStorageFeatures          f8    = {VK_STYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, &fF16};
            VkPhysicalDeviceFeatures2                    f2    = {VK_STYPE_PHYSICAL_DEVICE_FEATURES_2, &f8};
            vk_.GetPhysicalDeviceFeatures2(pd, &f2);

            if (!fCoop.cooperativeMatrix || !fVmm.vmm || !fVmm.vmmDevScope || !fF16.shaderInt8 || !f8.sb8) {
                continue;
            }

            uint32_t cm_cnt = 0;
            if (vk_.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &cm_cnt, nullptr) != VK_SUCCESS || cm_cnt == 0) continue;
            std::vector<VkCooperativeMatrixPropertiesKHR> cms(cm_cnt);
            for (auto& c : cms) { c = {}; c.sType = VK_STYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; }
            if (vk_.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &cm_cnt, cms.data()) != VK_SUCCESS) continue;

            CoopShape found = CoopShape::NONE;
            for (const auto& c : cms) {
                if (c.AType == VK_COMPONENT_TYPE_SINT8_KHR && c.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    c.CType == VK_COMPONENT_TYPE_SINT32_KHR && c.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    c.scope == VK_SCOPE_SUBGROUP_KHR) {
                    if (c.MSize == 16 && c.NSize == 16 && c.KSize == 32) { found = CoopShape::MMA_16x16x32; break; }
                    if (c.MSize == 8  && c.NSize == 16 && c.KSize == 32) { found = CoopShape::XMX_8x16x32;  break; }
                    if (c.MSize == 16 && c.NSize == 16 && c.KSize == 16) { found = CoopShape::WMMA_16x16x16; break; }
                }
            }
            if (found == CoopShape::NONE) continue;

            uint32_t qf_cnt = 0;
            vk_.GetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
            vk_.GetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfs.data());
            uint32_t qfam = UINT32_MAX;
            for (uint32_t i = 0; i < qf_cnt; ++i) {
                if (qfs[i].queueCount > 0 && (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                    qfam = i;
                    if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;
                }
            }
            if (qfam == UINT32_MAX) continue;

            int score = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100 :
                        (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 50 : 10);
            if (score > best.score) {
                best.pd = pd; best.qfam = qfam; best.shape = found; best.score = score;
                best.apiVer = p2.properties.apiVersion; best.devType = p2.properties.deviceType;
                best.vendorId = p2.properties.vendorID;
                best.sgSize = sgProps.subgroupSize;
                best.minSg = sgCtrlProps.minSubgroupSize ? sgCtrlProps.minSubgroupSize : sgProps.subgroupSize;
                best.maxSg = sgCtrlProps.maxSubgroupSize ? sgCtrlProps.maxSubgroupSize : sgProps.subgroupSize;
                best.reqSgStages = fSg.subgroupSizeControl ? sgCtrlProps.requiredSubgroupSizeStages : 0u;
                best.fullSg = (fSg.computeFullSubgroups != 0);
                best.hasExtSgCtrl = has_sgctrl_ext;
                best.hasPushDescExt = has_push_desc;
                best.name = p2.properties.deviceName;
            }
        }

        if (!best.pd) {
            err = "No Vulkan GPU with SINT8 VK_KHR_cooperative_matrix + VK_KHR_push_descriptor found";
            return false;
        }

        pd_ = best.pd;
        qfam_ = best.qfam;
        shape_ = best.shape;
        is_uma_ = (best.devType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        req_sg_supported_ = ((best.reqSgStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0);
        full_sg_supported_ = best.fullSg;

        vk_.GetPhysicalDeviceMemoryProperties(pd_, &mem_props_);
        max_dev_local_heap_ = 0;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if (mem_props_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                uint64_t hsz = mem_props_.memoryHeaps[mem_props_.memoryTypes[i].heapIndex].size;
                if (hsz > max_dev_local_heap_) max_dev_local_heap_ = hsz;
            }
        }

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR eCoop = {VK_STYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, nullptr, VK_TRUE, VK_FALSE};
        VkPhysicalDeviceSubgroupSizeControlFeatures  eSg   = {VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, &eCoop, req_sg_supported_ ? VK_TRUE : VK_FALSE, full_sg_supported_ ? VK_TRUE : VK_FALSE};
        VkPhysicalDeviceVulkanMemoryModelFeatures    eVmm  = {VK_STYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, &eSg, VK_TRUE, VK_TRUE, VK_FALSE};
        VkPhysicalDeviceShaderFloat16Int8Features    eF16  = {VK_STYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &eVmm, VK_FALSE, VK_TRUE};
        VkPhysicalDevice8BitStorageFeatures          e8    = {VK_STYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, &eF16, VK_TRUE, VK_FALSE, VK_FALSE};
        VkPhysicalDeviceFeatures2                    e2    = {VK_STYPE_PHYSICAL_DEVICE_FEATURES_2, &e8, {}};

        std::vector<const char*> dev_exts = {"VK_KHR_cooperative_matrix"};
        if (best.hasPushDescExt) dev_exts.push_back("VK_KHR_push_descriptor");
        if (best.apiVer < VK_API_1_3 && best.hasExtSgCtrl && req_sg_supported_) {
            dev_exts.push_back("VK_EXT_subgroup_size_control");
        }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {VK_STYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam_, 1, &prio};
        VkDeviceCreateInfo dci = {VK_STYPE_DEVICE_CREATE_INFO, &e2, 0, 1, &qci, 0, nullptr, (uint32_t)dev_exts.size(), dev_exts.data(), nullptr};
        if (vk_.CreateDevice(pd_, &dci, nullptr, &dev_) != VK_SUCCESS || !dev_) {
            err = "vkCreateDevice failed"; return false;
        }
        if (!vk_.load_device_fns(dev_)) { err = "Failed loading Vulkan device functions"; return false; }

        vk_.GetDeviceQueue(dev_, qfam_, 0, &queue_);

        for (int i = 0; i < 2; ++i) {
            VkCommandPoolCreateInfo pci = {VK_STYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qfam_};
            if (vk_.CreateCommandPool(dev_, &pci, nullptr, &pool_[i]) != VK_SUCCESS) { err = "CreateCommandPool failed"; return false; }
            VkCommandBufferAllocateInfo cbai = {VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool_[i], 0, 1};
            if (vk_.AllocateCommandBuffers(dev_, &cbai, &cmd_[i]) != VK_SUCCESS) { err = "AllocateCommandBuffers failed"; return false; }
            VkFenceCreateInfo fci = {VK_STYPE_FENCE_CREATE_INFO, nullptr, 0};
            if (vk_.CreateFence(dev_, &fci, nullptr, &fence_[i]) != VK_SUCCESS) { err = "CreateFence failed"; return false; }
            slot_pending_[i] = false;
        }

        // Single shared Push-Descriptor Set Layout (10 StorageBuffer bindings, zero descriptor pools!)
        VkDescriptorSetLayoutBinding bindings[10];
        for (uint32_t i = 0; i < 10u; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci = {
            VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT, 10u, bindings
        };
        if (vk_.CreateDescriptorSetLayout(dev_, &dslci, nullptr, &desc_layout_) != VK_SUCCESS) {
            err = "CreateDescriptorSetLayout(PUSH_DESCRIPTOR) failed"; return false;
        }

        VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        VkPipelineLayoutCreateInfo plci = {VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &desc_layout_, 1, &pcr};
        if (vk_.CreatePipelineLayout(dev_, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
            err = "CreatePipelineLayout failed"; return false;
        }

        // Load persistent disk VkPipelineCache (cuts Intel Arc cold startup from ~1,700 ms -> ~185 ms!)
        size_t init_cache_sz = 0;
        std::wstring cache_wpath = get_pipeline_cache_path(best.vendorId, best.apiVer);
        std::vector<uint8_t> cache_blob;
        if (!cache_wpath.empty()) {
            HANDLE hf = CreateFileW(cache_wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hf != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER fsz = {};
                if (GetFileSizeEx(hf, &fsz) && fsz.QuadPart > 0 && fsz.QuadPart <= 64ll * 1024 * 1024) {
                    cache_blob.resize((size_t)fsz.QuadPart);
                    DWORD rd = 0;
                    if (ReadFile(hf, cache_blob.data(), (DWORD)cache_blob.size(), &rd, nullptr) && rd == cache_blob.size()) {
                        init_cache_sz = cache_blob.size();
                    } else {
                        cache_blob.clear();
                    }
                }
                CloseHandle(hf);
            }
        }
        VkPipelineCacheCreateInfo pcci = {VK_STYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, cache_blob.size(), cache_blob.empty() ? nullptr : cache_blob.data()};
        if (vk_.CreatePipelineCache(dev_, &pcci, nullptr, &pipe_cache_) != VK_SUCCESS) {
            pipe_cache_ = 0;
        }

        // Build auxiliary compute pipelines
        using namespace hpcm_vk_shaders;
        if (!make_pipe(vk_quant_act_64_spv,        vk_quant_act_64_spv_size,        0, p_q64_)     ||
            !make_pipe(vk_quant_act_256_spv,       vk_quant_act_256_spv_size,       0, p_q256_)    ||
            !make_pipe(vk_im2col_quant_pconv_spv,  vk_im2col_quant_pconv_spv_size,  0, p_im2colq_) ||
            !make_pipe(vk_merge_quant_pconv_spv,   vk_merge_quant_pconv_spv_size,   0, p_mergeq_)  ||
            !make_pipe(vk_pack2x2_quant_spv,       vk_pack2x2_quant_spv_size,       0, p_pack2q_)  ||
            !make_pipe(vk_unpack_2x2_spv,          vk_unpack_2x2_spv_size,          0, p_unpack2_) ||
            !make_pipe(vk_concat960_quant_spv,     vk_concat960_quant_spv_size,     0, p_cat960q_) ||
            !make_pipe(vk_dwconv3x3_quant_960_spv, vk_dwconv3x3_quant_960_spv_size, 0, p_dw960q_)  ||
            !make_pipe(vk_conv4x4_down_u8_f16_spv, vk_conv4x4_down_u8_f16_spv_size, 0, p_conv4_)   ||
            !make_pipe(vk_deconv4x4_up_u8_f16_spv, vk_deconv4x4_up_u8_f16_spv_size, 0, p_deconv4_) ||
            !make_pipe(vk_cross_attn_spv,          vk_cross_attn_spv_size,          0, p_attn_)    ||
            !make_pipe(vk_extract_s1_ctx_spv,      vk_extract_s1_ctx_spv_size,      0, p_exts1_)   ||
            !make_pipe(vk_extract_y_s1_s2_spv,     vk_extract_y_s1_s2_spv_size,     0, p_exty_)    ||
            !make_pipe(vk_trans_s1_to_s2_spv,      vk_trans_s1_to_s2_spv_size,      0, p_tr12_)    ||
            !make_pipe(vk_trans_s2_to_s3_spv,      vk_trans_s2_to_s3_spv_size,      0, p_tr23_)    ||
            !make_pipe(vk_encode_step_spv,         vk_encode_step_spv_size,         0, p_encstep_) ||
            !make_pipe(vk_gather_step_sidx_spv,    vk_gather_step_sidx_spv_size,    0, p_gathsidx_)||
            !make_pipe(vk_scatter_yq_add_mn_spv,   vk_scatter_yq_add_mn_spv_size,   0, p_scatyq_)  ||
            !make_pipe(vk_zero_u4_spv,             vk_zero_u4_spv_size,             0, p_zero_)) {
            err = "Failed compiling Vulkan auxiliary compute pipelines";
            return false;
        }

        // Build Cooperative Matrix GEMM pipelines for the detected hardware shape
        const char* env_sg = std::getenv("HPCM_VK_SG");
        uint32_t force_sg = env_sg ? (uint32_t)std::atoi(env_sg) : 0u;
        const char* env_tile = std::getenv("HPCM_VK_TILE");
        if (env_tile) {
            if (std::strcmp(env_tile, "64") == 0)       tile_mode_ = 1;
            else if (std::strcmp(env_tile, "64x128") == 0) tile_mode_ = 2;
            else if (std::strcmp(env_tile, "128") == 0) tile_mode_ = 3;
        }
        if (std::getenv("HPCM_VK_NO_OVERLAP")) no_overlap_ = true;

        const char* tag = "Vulkan CoopMat";
        if (shape_ == CoopShape::XMX_8x16x32) {
            // Intel Arc Xe2 / Xe-HPG XMX: SG=32 cuts GRF pressure in half and beats SG=16 by ~8-9%!
            bool try32 = (force_sg != 16u) && (!req_sg_supported_ || (best.minSg <= 32u && best.maxSg >= 32u));
            bool try16 = (force_sg != 32u) && req_sg_supported_ && (best.minSg <= 16u && best.maxSg >= 16u);
            if (try32 &&
                make_pipe(vk_gemm_8x16x32_64x64_sg32_spv,   vk_gemm_8x16x32_64x64_sg32_spv_size,   req_sg_supported_ ? 32u : 0u, p_gemm64_) &&
                make_pipe(vk_gemm_8x16x32_64x128_sg32_spv,  vk_gemm_8x16x32_64x128_sg32_spv_size,  req_sg_supported_ ? 32u : 0u, p_gemm64x128_) &&
                make_pipe(vk_gemm_8x16x32_128x128_sg32_spv, vk_gemm_8x16x32_128x128_sg32_spv_size, req_sg_supported_ ? 32u : 0u, p_gemm128_)) {
                tag = "Vulkan XMX 8x16x32 SG32";
            } else if (try16 &&
                make_pipe(vk_gemm_8x16x32_64x64_sg16_spv,   vk_gemm_8x16x32_64x64_sg16_spv_size,   16, p_gemm64_) &&
                make_pipe(vk_gemm_8x16x32_64x128_sg16_spv,  vk_gemm_8x16x32_64x128_sg16_spv_size,  16, p_gemm64x128_) &&
                make_pipe(vk_gemm_8x16x32_128x128_sg16_spv, vk_gemm_8x16x32_128x128_sg16_spv_size, 16, p_gemm128_)) {
                tag = "Vulkan XMX 8x16x32 SG16";
            } else {
                err = "Failed creating Intel XMX 8x16x32 cooperative matrix pipelines";
                return false;
            }
        } else if (shape_ == CoopShape::WMMA_16x16x16) {
            uint32_t sg = (req_sg_supported_ && best.minSg <= 32u && best.maxSg >= 32u) ? 32u : 0u;
            if (!make_pipe(vk_gemm_16x16x16_64x64_sg32_spv,   vk_gemm_16x16x16_64x64_sg32_spv_size,   sg, p_gemm64_) ||
                !make_pipe(vk_gemm_16x16x16_128x128_sg32_spv, vk_gemm_16x16x16_128x128_sg32_spv_size, sg, p_gemm128_)) {
                err = "Failed creating AMD WMMA 16x16x16 cooperative matrix pipelines";
                return false;
            }
            tag = "Vulkan WMMA 16x16x16";
        } else {
            uint32_t sg = (req_sg_supported_ && best.minSg <= 32u && best.maxSg >= 32u) ? 32u : 0u;
            if (!make_pipe(vk_gemm_16x16x32_64x64_sg32_spv,   vk_gemm_16x16x32_64x64_sg32_spv_size,   sg, p_gemm64_) ||
                !make_pipe(vk_gemm_16x16x32_128x128_sg32_spv, vk_gemm_16x16x32_128x128_sg32_spv_size, sg, p_gemm128_)) {
                err = "Failed creating Vulkan 16x16x32 cooperative matrix pipelines";
                return false;
            }
            tag = "Vulkan CoopMat 16x16x32";
        }

        // Persist updated pipeline cache to disk if new pipelines were compiled
        if (pipe_cache_ && !cache_wpath.empty()) {
            size_t new_sz = 0;
            if (vk_.GetPipelineCacheData(dev_, pipe_cache_, &new_sz, nullptr) == VK_SUCCESS &&
                new_sz > 0 && new_sz != init_cache_sz && new_sz <= 64ull * 1024 * 1024) {
                std::vector<uint8_t> out_blob(new_sz);
                if (vk_.GetPipelineCacheData(dev_, pipe_cache_, &new_sz, out_blob.data()) == VK_SUCCESS && new_sz > 0) {
                    std::wstring tmp = cache_wpath + L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
                    HANDLE hf = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
                    if (hf != INVALID_HANDLE_VALUE) {
                        DWORD wr = 0;
                        BOOL ok = WriteFile(hf, out_blob.data(), (DWORD)new_sz, &wr, nullptr) && (wr == new_sz);
                        CloseHandle(hf);
                        if (ok) MoveFileExW(tmp.c_str(), cache_wpath.c_str(), MOVEFILE_REPLACE_EXISTING);
                        else DeleteFileW(tmp.c_str());
                    }
                }
            }
        }

        dev_name_ = best.name + " (" + tag + ")";
        begin_slot(0);
        if (!upload_all_weights(err)) return false;
        return true;
    }

    bool is_gpu() const override { return true; }
    std::string device_name() const override { return dev_name_; }

private:
    static std::wstring get_pipeline_cache_path(uint32_t vendor_id, uint32_t api_ver) {
        wchar_t buf[MAX_PATH] = {};
        DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return L"";
        std::filesystem::path dir = std::filesystem::path(buf) / L"HPCM";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        wchar_t fname[64];
        swprintf_s(fname, L"vk_cache_v25_%04x_%08x.bin", vendor_id, api_ver);
        return (dir / fname).wstring();
    }

    bool make_pipe(const uint32_t* code, size_t code_bytes, uint32_t req_sg, VkPipeline& out_pipe) {
        VkShaderModuleCreateInfo smci = {VK_STYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code_bytes, code};
        VkShaderModule mod = 0;
        if (vk_.CreateShaderModule(dev_, &smci, nullptr, &mod) != VK_SUCCESS || !mod) return false;

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci = {VK_STYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CI, nullptr, req_sg};
        VkPipelineShaderStageCreateInfo st = {};
        st.sType = VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = mod;
        st.pName = "main";
        if (req_sg > 0u) {
            st.pNext = &sgci;
            if (full_sg_supported_) st.flags = VK_PIPELINE_STAGE_REQ_FULL_SUBGROUPS_BIT;
        }
        VkComputePipelineCreateInfo cpci = {VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pipe_layout_, 0, -1};
        VkResult r = vk_.CreateComputePipelines(dev_, pipe_cache_, 1, &cpci, nullptr, &out_pipe);
        vk_.DestroyShaderModule(dev_, mod, nullptr);
        if (r != VK_SUCCESS || !out_pipe) return false;
        all_pipelines_.push_back(out_pipe);
        return true;
    }

    uint32_t find_mem_type(uint32_t type_bits, VkFlags required, VkFlags preferred, uint64_t min_heap = 0) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) &&
                ((mem_props_.memoryTypes[i].propertyFlags & (required | preferred)) == (required | preferred)) &&
                mem_props_.memoryHeaps[mem_props_.memoryTypes[i].heapIndex].size >= min_heap)
                return i;
        }
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & required) == required))
                return i;
        }
        return UINT32_MAX;
    }

    void destroy_retired() {
        for (auto& b : retired_) {
            if (b.mapped && b.mem) vk_.UnmapMemory(dev_, b.mem);
            if (b.buf) vk_.DestroyBuffer(dev_, b.buf, nullptr);
            if (b.mem) vk_.FreeMemory(dev_, b.mem, nullptr);
        }
        retired_.clear();
    }

    bool alloc_buf(VkGpuBuf& b, uint64_t bytes, VkFlags usage, VkFlags req_mem, VkFlags pref_mem, bool map_it, uint64_t min_heap = 0) {
        uint64_t sz = align256(std::max<uint64_t>(bytes, 256ull));
        if (b.buf && b.bytes >= sz) return true;
        if (b.buf) {
            retired_.push_back(b);
            b = {};
        }
        VkBufferCreateInfo bci = {VK_STYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, 0, 0, nullptr};
        if (vk_.CreateBuffer(dev_, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr = {};
        vk_.GetBufferMemoryRequirements(dev_, b.buf, &mr);
        uint32_t mt = find_mem_type(mr.memoryTypeBits, req_mem, pref_mem, min_heap);
        if (mt == UINT32_MAX) { vk_.DestroyBuffer(dev_, b.buf, nullptr); b.buf = 0; return false; }

        VkMemoryAllocateInfo mai = {VK_STYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (vk_.AllocateMemory(dev_, &mai, nullptr, &b.mem) != VK_SUCCESS) {
            vk_.DestroyBuffer(dev_, b.buf, nullptr); b.buf = 0; return false;
        }
        if (vk_.BindBufferMemory(dev_, b.buf, b.mem, 0) != VK_SUCCESS) {
            vk_.FreeMemory(dev_, b.mem, nullptr); vk_.DestroyBuffer(dev_, b.buf, nullptr); b = {}; return false;
        }
        b.bytes = sz;
        if (map_it) {
            void* p = nullptr;
            if (vk_.MapMemory(dev_, b.mem, 0, sz, 0, &p) == VK_SUCCESS) b.mapped = static_cast<uint8_t*>(p);
        }
        return true;
    }

    bool ensure_gpu_buf(VkGpuBuf& b, uint64_t bytes) {
        // Guard against 32-bit signed SSBO offset wrap (>2 GiB single buffer on SPIR-V drivers)
        if (bytes > 0x7FFFFF00ull) return false;
        VkFlags pref = is_uma_ ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : 0u;
        uint64_t min_h = is_uma_ ? (max_dev_local_heap_ / 2ull) : 0ull;
        return alloc_buf(b, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, pref, false, min_h);
    }

    void begin_slot(int s) {
        if (slot_pending_[s]) {
            vk_.WaitForFences(dev_, 1, &fence_[s], VK_TRUE, UINT64_MAX);
            vk_.ResetFences(dev_, 1, &fence_[s]);
            slot_pending_[s] = false;
        }
        vk_.ResetCommandPool(dev_, pool_[s], 0);
        VkCommandBufferBeginInfo bi = {VK_STYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk_.BeginCommandBuffer(cmd_[s], &bi);
        cur_slot_ = s;
        cur_cmd_ = cmd_[s];
    }

    void wait_slot(int s) {
        if (slot_pending_[s]) {
            vk_.WaitForFences(dev_, 1, &fence_[s], VK_TRUE, UINT64_MAX);
            vk_.ResetFences(dev_, 1, &fence_[s]);
            slot_pending_[s] = false;
        }
    }

    int submit_async() {
        int sub = cur_slot_;
        vk_.EndCommandBuffer(cmd_[sub]);
        VkSubmitInfo si = {VK_STYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_[sub], 0, nullptr};
        vk_.QueueSubmit(queue_, 1, &si, fence_[sub]);
        slot_pending_[sub] = true;
        begin_slot(sub ^ 1);
        return sub;
    }

    void flush_and_wait() {
        int sub = submit_async();
        wait_slot(sub);
        destroy_retired();
        up_cursor_ = 0;
    }

    void barrier_compute() {
        VkMemoryBarrier mb = {VK_STYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vk_.CmdPipelineBarrier(cur_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_transfer_to_compute() {
        VkMemoryBarrier mb = {VK_STYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vk_.CmdPipelineBarrier(cur_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_compute_to_transfer() {
        VkMemoryBarrier mb = {VK_STYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vk_.CmdPipelineBarrier(cur_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_compute_to_transfer_write() {
        VkMemoryBarrier mb = {VK_STYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        vk_.CmdPipelineBarrier(cur_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_transfer_to_host() {
        VkMemoryBarrier mb = {VK_STYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vk_.CmdPipelineBarrier(cur_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void upload_to_gpu(VkGpuBuf& dst, const void* data, uint64_t bytes) {
        uint64_t aligned = align256(bytes);
        if (!staging_up_.buf || up_cursor_ + aligned > staging_up_.bytes) {
            if (staging_up_.buf && up_cursor_ > 0) flush_and_wait();
            uint64_t new_cap = std::max<uint64_t>(aligned, std::max<uint64_t>(staging_up_.bytes * 2, 32ull * 1024 * 1024));
            alloc_buf(staging_up_, new_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            up_cursor_ = 0;
        }
        uint64_t off = up_cursor_;
        up_cursor_ += aligned;
        std::memcpy(staging_up_.mapped + off, data, (size_t)bytes);
        barrier_compute_to_transfer_write();
        VkBufferCopy cp = {off, 0, bytes};
        vk_.CmdCopyBuffer(cur_cmd_, staging_up_.buf, dst.buf, 1, &cp);
        barrier_transfer_to_compute();
    }

    int kickoff_readback(VkGpuBuf& src, uint64_t bytes) {
        alloc_buf(staging_rb_, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
        barrier_compute_to_transfer();
        VkBufferCopy cp = {0, 0, bytes};
        vk_.CmdCopyBuffer(cur_cmd_, src.buf, staging_rb_.buf, 1, &cp);
        barrier_transfer_to_host();
        return submit_async();
    }

    void readback_from_gpu(VkGpuBuf& src, void* out_data, uint64_t bytes) {
        int s = kickoff_readback(src, bytes);
        wait_slot(s);
        std::memcpy(out_data, staging_rb_.mapped, (size_t)bytes);
        destroy_retired();
        up_cursor_ = 0;
    }

    template <typename T>
    void dispatch(VkPipeline pipe, std::initializer_list<VkBufView> bufs, const T& pc,
                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, bool bar = true) {
        static_assert(sizeof(T) <= 64, "Push constant > 64 bytes");
        VkDescriptorBufferInfo infos[10];
        VkWriteDescriptorSet writes[10];
        uint32_t cnt = 0;
        for (const VkBufView& bv : bufs) {
            infos[cnt] = {bv.buf, bv.off, bv.sz};
            writes[cnt] = {
                VK_STYPE_WRITE_DESCRIPTOR_SET, nullptr, 0, cnt, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[cnt], nullptr
            };
            ++cnt;
        }
        vk_.CmdBindPipeline(cur_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk_.CmdPushDescriptorSetKHR(cur_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, cnt, writes);
        vk_.CmdPushConstants(cur_cmd_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(T), &pc);
        vk_.CmdDispatch(cur_cmd_, gx, gy, gz);
        if (bar) barrier_compute();
    }

    void dispatch_zero(VkGpuBuf& dst, uint64_t bytes) {
        uint32_t num_u4 = (uint32_t)((bytes + 15ull) / 16ull);
        PCZero pc = {num_u4};
        dispatch(p_zero_, {view_of(dst)}, pc, (num_u4 + 255u) / 256u);
    }

    // ---- Upload All Model Weights into Single Contiguous Device Buffer ----
    bool upload_all_weights(std::string& err) {
        std::vector<uint8_t> blob;
        blob.reserve(96 * 1024 * 1024);
        struct Slice { uint64_t off, sz; };
        auto push_bytes = [&](const void* ptr, size_t nbytes) -> Slice {
            uint64_t off = align256(blob.size());
            uint64_t sz  = align256(std::max<size_t>(nbytes, 16u));
            blob.resize((size_t)(off + sz), 0);
            std::memcpy(blob.data() + off, ptr, nbytes);
            return {off, sz};
        };

        struct PendingQL { VkQLinear* dst; Slice w, s, ws, b; };
        struct PendingDW { VkDWConvRB* dst; Slice dw_w, dw_b; };
        std::vector<PendingQL> pqls;
        std::vector<PendingDW> pdws;

        auto stage_ql = [&](const QLinearWeights& src, VkQLinear& dst) {
            dst.N = (uint32_t)src.N; dst.K = (uint32_t)src.K;
            pqls.push_back({&dst,
                push_bytes(src.w_raw,  (size_t)src.N * src.K),
                push_bytes(src.scale,  (size_t)src.N * sizeof(float)),
                push_bytes(src.wsum_s, (size_t)src.N * sizeof(float)),
                push_bytes(src.bias,   (size_t)src.N * sizeof(float))});
        };
        auto stage_pconv = [&](const PConvRBWeights& src, VkPConvRB& dst) {
            dst.C = (uint32_t)src.C; dst.N1 = (uint32_t)src.N1;
            stage_ql(src.pconv, dst.pconv); stage_ql(src.c1, dst.c1); stage_ql(src.c2, dst.c2);
        };
        auto stage_dw = [&](const DWConvRBWeights& src, VkDWConvRB& dst) {
            dst.C = (uint32_t)src.C;
            pdws.push_back({&dst,
                push_bytes(src.dw_w, (size_t)9 * src.C * sizeof(float)),
                push_bytes(src.dw_b, (size_t)src.C * sizeof(float))});
            stage_ql(src.c1, dst.c1); stage_ql(src.c2, dst.c2);
        };

        Slice sl_ga_c0_w = push_bytes(m_.ga_c0_w, 96 * 48 * sizeof(float));
        Slice sl_ga_c0_b = push_bytes(m_.ga_c0_b, 96 * sizeof(float));
        stage_pconv(m_.ga_rb0, ga_rb0_); stage_pconv(m_.ga_rb1, ga_rb1_);
        stage_ql(m_.ga_d1, ga_d1_);
        stage_pconv(m_.ga_rb2, ga_rb2_); stage_pconv(m_.ga_rb3, ga_rb3_);
        stage_ql(m_.ga_d2, ga_d2_);
        ga_rbm_.resize(m_.ga_rbm.size());
        for (size_t i = 0; i < m_.ga_rbm.size(); ++i) stage_pconv(m_.ga_rbm[i], ga_rbm_[i]);
        stage_ql(m_.ga_d3, ga_d3_);

        stage_ql(m_.gs_u0, gs_u0_);
        gs_rbm_.resize(m_.gs_rbm.size());
        for (size_t i = 0; i < m_.gs_rbm.size(); ++i) stage_pconv(m_.gs_rbm[i], gs_rbm_[i]);
        stage_ql(m_.gs_u1, gs_u1_);
        stage_pconv(m_.gs_rb0, gs_rb0_); stage_pconv(m_.gs_rb1, gs_rb1_);
        stage_ql(m_.gs_u2, gs_u2_);
        stage_pconv(m_.gs_rb2, gs_rb2_); stage_pconv(m_.gs_rb3, gs_rb3_);
        Slice sl_gs_cl_w = push_bytes(m_.gs_cl_w, 3 * 16 * 96 * sizeof(float));
        Slice sl_gs_cl_b = push_bytes(m_.gs_cl_b, 3 * sizeof(float));

        stage_pconv(m_.ha_rb0, ha_rb0_); stage_ql(m_.ha_d1, ha_d1_);
        stage_pconv(m_.ha_rb1, ha_rb1_); stage_pconv(m_.ha_rb2, ha_rb2_); stage_pconv(m_.ha_rb3, ha_rb3_);
        stage_ql(m_.ha_d2, ha_d2_);

        stage_ql(m_.hs_u0, hs_u0_);
        stage_pconv(m_.hs_rb0, hs_rb0_); stage_pconv(m_.hs_rb1, hs_rb1_); stage_pconv(m_.hs_rb2, hs_rb2_);
        stage_ql(m_.hs_u1, hs_u1_);
        stage_pconv(m_.hs_rb3, hs_rb3_);

        sp12_b1_.resize(m_.sp12_b1.size());
        for (size_t i = 0; i < m_.sp12_b1.size(); ++i) stage_dw(m_.sp12_b1[i], sp12_b1_[i]);
        sp12_b2_.resize(m_.sp12_b2.size());
        for (size_t i = 0; i < m_.sp12_b2.size(); ++i) stage_dw(m_.sp12_b2[i], sp12_b2_[i]);
        stage_ql(m_.sp12_out, sp12_out_);

        sp3_b1_.resize(m_.sp3_b1.size());
        for (size_t i = 0; i < m_.sp3_b1.size(); ++i) stage_dw(m_.sp3_b1[i], sp3_b1_[i]);
        sp3_b2_.resize(m_.sp3_b2.size());
        for (size_t i = 0; i < m_.sp3_b2.size(); ++i) stage_dw(m_.sp3_b2[i], sp3_b2_[i]);
        stage_ql(m_.sp3_out, sp3_out_);

        stage_ql(m_.adp_s1[0], adp_s1_[0]);
        for (int i = 0; i < 3; ++i) stage_ql(m_.adp_s2[i], adp_s2_[i]);
        for (int i = 0; i < 6; ++i) stage_ql(m_.adp_s3[i], adp_s3_[i]);

        Slice sl_adapt[10];
        for (int i = 0; i < 10; ++i) sl_adapt[i] = push_bytes(m_.adaptive_params + i * 960, 960 * sizeof(float));

        auto stage_attn = [&](const CrossAttnWeights& s, VkCrossAttn& d) {
            d.C = (uint32_t)s.C; d.ws = (uint32_t)s.window_size; d.heads = (uint32_t)s.num_heads;
            stage_ql(s.q, d.q); stage_ql(s.k, d.k); stage_ql(s.v, d.v); stage_ql(s.o, d.o);
        };
        stage_attn(m_.attn_s1, attn_s1_);
        stage_attn(m_.attn_s2, attn_s2_);
        stage_attn(m_.attn_s3, attn_s3_);

        stage_ql(m_.ctx0, ctx0_);
        stage_ql(m_.ctx1, ctx1_);

        Slice sl_scale_tbl = push_bytes(m_.scale_lookup.table, 64 * sizeof(float));

        if (!ensure_gpu_buf(weight_buf_, blob.size())) {
            err = "Failed to allocate Vulkan GPU weight buffer"; return false;
        }
        VkGpuBuf up;
        if (!alloc_buf(up, blob.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true)) {
            err = "Failed to allocate Vulkan weight upload buffer"; return false;
        }
        std::memcpy(up.mapped, blob.data(), blob.size());
        VkBufferCopy cp = {0, 0, blob.size()};
        vk_.CmdCopyBuffer(cur_cmd_, up.buf, weight_buf_.buf, 1, &cp);
        barrier_transfer_to_compute();
        flush_and_wait();

        vk_.UnmapMemory(dev_, up.mem);
        vk_.DestroyBuffer(dev_, up.buf, nullptr);
        vk_.FreeMemory(dev_, up.mem, nullptr);

        auto mk_w = [&](Slice sl) -> VkBufView { return {weight_buf_.buf, sl.off, sl.sz}; };
        for (auto& pq : pqls) {
            pq.dst->w = mk_w(pq.w); pq.dst->s = mk_w(pq.s);
            pq.dst->ws = mk_w(pq.ws); pq.dst->b = mk_w(pq.b);
        }
        for (auto& pd : pdws) {
            pd.dst->dw_w = mk_w(pd.dw_w); pd.dst->dw_b = mk_w(pd.dw_b);
        }
        ga_c0_w_ = mk_w(sl_ga_c0_w); ga_c0_b_ = mk_w(sl_ga_c0_b);
        gs_cl_w_ = mk_w(sl_gs_cl_w); gs_cl_b_ = mk_w(sl_gs_cl_b);
        scale_tbl_ = mk_w(sl_scale_tbl);
        for (int i = 0; i < 10; ++i) adapt_[i] = mk_w(sl_adapt[i]);
        return true;
    }

    // ---- Compute Dispatch Primitives ----

    void dispatch_quant_act(VkBufView x_v, uint32_t M, uint32_t K_in, uint32_t K_pad, bool is_fp16 = false) {
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * K_pad);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        PCQuant pc = {M, K_in, K_pad / 4u, is_fp16 ? 1u : 0u};
        dispatch((K_in <= 512u) ? p_q64_ : p_q256_,
                 {x_v, view_of(q_i8_buf_), view_of(q_sc_buf_), view_of(q_mn_buf_)}, pc, M);
    }

    void dispatch_gemm_prequant(uint32_t M, const VkQLinear& W, VkBufView out_v,
                                uint32_t flags = 0, VkBufView res_v = {},
                                VkBufView adp_v = {},
                                uint32_t out_stride = 0, uint32_t out_offset = 0) {
        PCGemm pc = {M, W.N, W.K / 4u, flags, out_stride, out_offset};
        std::initializer_list<VkBufView> bufs = {
            view_of(q_i8_buf_), W.w, view_of(q_sc_buf_), view_of(q_mn_buf_),
            W.s, W.ws, W.b,
            res_v.valid() ? res_v : W.b,
            adp_v.valid() ? adp_v : W.b,
            out_v
        };
        if (tile_mode_ == 1) {
            dispatch(p_gemm64_, bufs, pc, (W.N + 63u) / 64u, (M + 63u) / 64u);
            return;
        }
        if (tile_mode_ == 2 && p_gemm64x128_) {
            dispatch(p_gemm64x128_, bufs, pc, (W.N + 127u) / 128u, (M + 63u) / 64u);
            return;
        }
        if (tile_mode_ == 3) {
            dispatch(p_gemm128_, bufs, pc, (W.N + 127u) / 128u, (M + 127u) / 128u);
            return;
        }
        uint32_t g128 = ((W.N + 127u) / 128u) * ((M + 127u) / 128u);
        if (W.N <= 96u || M <= 32u) {
            dispatch(p_gemm64_, bufs, pc, (W.N + 63u) / 64u, (M + 63u) / 64u);
        } else if (g128 >= 48u) {
            dispatch(p_gemm128_, bufs, pc, (W.N + 127u) / 128u, (M + 127u) / 128u);
        } else if (p_gemm64x128_) {
            dispatch(p_gemm64x128_, bufs, pc, (W.N + 127u) / 128u, (M + 63u) / 64u);
        } else {
            dispatch(p_gemm64_, bufs, pc, (W.N + 63u) / 64u, (M + 63u) / 64u);
        }
    }

    void dispatch_qlinear(VkBufView x_v, uint32_t M, const VkQLinear& W,
                          VkBufView out_v, uint32_t flags = 0,
                          VkBufView res_v = {}, VkBufView adp_v = {},
                          bool in_fp16 = false) {
        dispatch_quant_act(x_v, M, W.K, W.K, in_fp16);
        dispatch_gemm_prequant(M, W, out_v, flags, res_v, adp_v);
    }

    void dispatch_conv2x2_down(VkBufView in_v, uint32_t H, uint32_t W, uint32_t Cin,
                               const VkQLinear& Wq, VkBufView out_v, bool in_fp16, bool out_fp16) {
        uint32_t M = (H / 2u) * (W / 2u);
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * Wq.K);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        PCPack2 pc = {H, W, Cin, in_fp16 ? 1u : 0u};
        dispatch(p_pack2q_, {in_v, view_of(q_i8_buf_), view_of(q_sc_buf_), view_of(q_mn_buf_)}, pc, M);
        dispatch_gemm_prequant(M, Wq, out_v, out_fp16 ? 8u : 0u);
    }

    void dispatch_deconv2x2_up(VkBufView in_v, uint32_t H, uint32_t W, uint32_t Cout,
                               const VkQLinear& Wq, VkBufView out_v, bool in_fp16, bool out_fp16) {
        uint32_t M = H * W;
        uint64_t esz = out_fp16 ? 2ull : 4ull;
        ensure_gpu_buf(pack_buf_, (uint64_t)M * 4u * Cout * esz);
        dispatch_qlinear(in_v, M, Wq, view_of(pack_buf_), out_fp16 ? 8u : 0u, {}, {}, in_fp16);
        uint32_t total = M * 4u * (Cout / 4u);
        PCUnpack2 pc = {H, W, Cout, out_fp16 ? 1u : 0u};
        dispatch(p_unpack2_, {view_of(pack_buf_), out_v}, pc, (total + 255u) / 256u);
    }

    bool dispatch_pconv_rb(VkGpuBuf& x_buf, uint32_t H, uint32_t W, const VkPConvRB& rb, bool fp16,
                           bool check_cancel = false, bool flush_chunks = false) {
        uint32_t C = rb.C, N1 = rb.N1, M = H * W;
        uint64_t esz = fp16 ? 2ull : 4ull;
        uint32_t f16_flag = fp16 ? 8u : 0u;
        if (!ensure_gpu_buf(tmp_n1_buf_, (uint64_t)M * N1 * esz)) return false;

        uint32_t max_chunk = is_uma_ ? 32768u : 65536u;
        uint32_t strip_rows = std::max(1u, std::min(H, max_chunk / std::max(1u, W)));
        while (strip_rows > 1u && ((uint64_t)strip_rows * W * N1 * esz) % 256ull != 0ull) --strip_rows;

        int chunk_cnt = 0;
        for (uint32_t y0 = 0; y0 < H; y0 += strip_rows) {
            if (check_cancel && is_cancelled()) return false;
            uint32_t rows = std::min(strip_rows, H - y0);
            uint32_t ms = rows * W;
            if (!ensure_gpu_buf(q_i8_buf_, (uint64_t)ms * rb.pconv.K) ||
                !ensure_gpu_buf(q_sc_buf_, (uint64_t)ms * 4u) ||
                !ensure_gpu_buf(q_mn_buf_, (uint64_t)ms * 4u)) return false;
            PCIm2Col pc = {H, W, C, N1, rb.pconv.K / 4u, y0, rows, fp16 ? 1u : 0u};
            dispatch(p_im2colq_, {view_of(x_buf), view_of(q_i8_buf_), view_of(q_sc_buf_), view_of(q_mn_buf_)}, pc, ms);
            uint64_t dst_off = (uint64_t)y0 * W * N1 * esz;
            dispatch_gemm_prequant(ms, rb.pconv, view_of(tmp_n1_buf_, dst_off), f16_flag);
            if (flush_chunks && ((++chunk_cnt & 15) == 0)) flush_and_wait();
        }

        uint32_t chunk_m = std::min(M, max_chunk);
        while (chunk_m > 16u && ((uint64_t)chunk_m * C * esz) % 256ull != 0ull) chunk_m -= 16u;
        if (!ensure_gpu_buf(tmp2_buf_, (uint64_t)chunk_m * rb.c1.N * esz)) return false;
        chunk_cnt = 0;
        for (uint32_t m0 = 0; m0 < M; m0 += chunk_m) {
            if (check_cancel && is_cancelled()) return false;
            uint32_t cm = std::min(chunk_m, M - m0);
            if (!ensure_gpu_buf(q_i8_buf_, (uint64_t)cm * C) ||
                !ensure_gpu_buf(q_sc_buf_, (uint64_t)cm * 4u) ||
                !ensure_gpu_buf(q_mn_buf_, (uint64_t)cm * 4u)) return false;
            PCMerge mp = {cm, C, N1, fp16 ? 1u : 0u, m0 * N1, m0 * C};
            dispatch(p_mergeq_, {view_of(tmp_n1_buf_), view_of(x_buf), view_of(q_i8_buf_), view_of(q_sc_buf_), view_of(q_mn_buf_)}, mp, cm);
            uint64_t x_off = (uint64_t)m0 * C * esz;
            dispatch_gemm_prequant(cm, rb.c1, view_of(tmp2_buf_), 1u | f16_flag);
            VkBufView x_slice = view_of(x_buf, x_off);
            dispatch_qlinear(view_of(tmp2_buf_), cm, rb.c2, x_slice, 2u | f16_flag, x_slice, {}, fp16);
            if (flush_chunks && ((++chunk_cnt & 15) == 0)) flush_and_wait();
        }
        return true;
    }

    void dispatch_dwconv_rb(VkGpuBuf& x_buf, uint32_t H, uint32_t W, const VkDWConvRB& rb, VkBufView post_mul = {}) {
        uint32_t M = H * W;
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * 960u);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(tmp2_buf_, (uint64_t)M * rb.c1.N * 4u);
        PCDW960 dp = {H, W};
        dispatch(p_dw960q_, {view_of(x_buf), rb.dw_w, rb.dw_b, view_of(q_i8_buf_), view_of(q_sc_buf_), view_of(q_mn_buf_)}, dp, (W + 7u) / 8u, H);
        dispatch_gemm_prequant(M, rb.c1, view_of(tmp2_buf_), 1u);
        uint32_t flags = post_mul.valid() ? (2u | 4u) : 2u;
        dispatch_qlinear(view_of(tmp2_buf_), M, rb.c2, view_of(x_buf), flags, view_of(x_buf), post_mul, false);
    }

    void dispatch_spatial_prior(VkGpuBuf& buf, uint32_t H, uint32_t W,
                                const std::vector<VkDWConvRB>& b1, const std::vector<VkDWConvRB>& b2,
                                const VkQLinear& out_conv, VkBufView adapt, VkGpuBuf& out_640) {
        for (size_t k = 0; k < b1.size(); ++k) dispatch_dwconv_rb(buf, H, W, b1[k], (k + 1 == b1.size()) ? adapt : VkBufView{});
        for (size_t k = 0; k < b2.size(); ++k) dispatch_dwconv_rb(buf, H, W, b2[k], {});
        dispatch_qlinear(view_of(buf), H * W, out_conv, view_of(out_640));
    }

    void dispatch_adaptor(VkGpuBuf& ctx640, VkGpuBuf& yhat320, uint32_t M, const VkQLinear& adp, VkGpuBuf& out960) {
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * 960u);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        PCCat960 pc = {M};
        dispatch(p_cat960q_, {view_of(ctx640), view_of(yhat320), view_of(q_i8_buf_), view_of(q_sc_buf_), view_of(q_mn_buf_)}, pc, M);
        dispatch_gemm_prequant(M, adp, view_of(out960));
    }

    void dispatch_cross_attn(VkGpuBuf& x_t, VkGpuBuf& h_prev, uint32_t H, uint32_t W, const VkCrossAttn& a, VkGpuBuf& h_out) {
        uint32_t M = H * W;
        uint64_t bytes = (uint64_t)M * a.C * 4u;
        // Alias Q/K/V inside tmp2_buf_ (3 * M * 640 * 4) and O inside buf_a_ (M * 960 * 4) — saves 2 GB VRAM on 48 MP!
        ensure_gpu_buf(tmp2_buf_, bytes * 3ull);
        ensure_gpu_buf(buf_a_, bytes);
        VkBufView v_q = {tmp2_buf_.buf, 0ull, bytes};
        VkBufView v_k = {tmp2_buf_.buf, bytes, bytes};
        VkBufView v_v = {tmp2_buf_.buf, bytes * 2ull, bytes};
        VkBufView v_o = {buf_a_.buf,    0ull, bytes};

        dispatch_quant_act(view_of(x_t), M, a.C, a.q.K, false);
        dispatch_gemm_prequant(M, a.q, v_q);
        dispatch_gemm_prequant(M, a.o, v_o);

        dispatch_quant_act(view_of(h_prev), M, a.C, a.k.K, false);
        dispatch_gemm_prequant(M, a.k, v_k);
        dispatch_gemm_prequant(M, a.v, v_v);

        float inv_sqrt = 1.0f / std::sqrt(20.0f);
        uint32_t inv_bits = 0; std::memcpy(&inv_bits, &inv_sqrt, 4);
        PCAttn ap = {H, W, a.C, a.ws, a.heads, inv_bits};
        dispatch(p_attn_, {v_q, v_k, v_v, v_o, view_of(h_out)},
                 ap, (H / a.ws) * (W / a.ws) * a.heads);
    }

    // ---- Subnetworks on Vulkan GPU ----

    bool gpu_g_a(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride, uint32_t Hp, uint32_t Wp, std::string& err) {
        const bool prog = has_progress_cb();
        const bool huge = ((uint64_t)Hp * Wp >= 10000000ull);
        auto stage_sync = [&](int32_t pm, int32_t cap, const char* lbl) -> bool {
            if (prog || huge) flush_and_wait();
            if (prog && !report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
            return true;
        };

        uint32_t pad_l = (Wp - w) / 2u, pad_t = (Hp - h) / 2u;
        uint64_t rgb_bytes = (uint64_t)h * stride;
        if (!ensure_gpu_buf(rgb_in_buf_, rgb_bytes)) { err = "GPU out of memory for input buffer"; return false; }
        upload_to_gpu(rgb_in_buf_, rgb, rgb_bytes);

        uint32_t h1 = Hp / 2u, w1 = Wp / 2u;
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 96u * 2u)) { err = "GPU out of memory in g_a stage 1"; return false; }
        PCConv4 cp = {w, h, stride, Wp, Hp, pad_l, pad_t};
        dispatch(p_conv4_, {view_of(rgb_in_buf_), ga_c0_w_, ga_c0_b_, view_of(buf_b_)}, cp, (w1 + 3u) / 4u, h1);
        if (!dispatch_pconv_rb(buf_b_, h1, w1, ga_rb0_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a rb0"; return false;
        }
        if (huge && !stage_sync(70, 135, "Analyzing image (1 of 4)...")) return false;
        if (!dispatch_pconv_rb(buf_b_, h1, w1, ga_rb1_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a rb1"; return false;
        }
        if (!stage_sync(135, 240, "Analyzing image (2 of 4)...")) return false;

        uint32_t h2 = h1 / 2u, w2 = w1 / 2u;
        if (!ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 192u * 2u)) { err = "GPU out of memory in g_a stage 2"; return false; }
        dispatch_conv2x2_down(view_of(buf_b_), h1, w1, 96u, ga_d1_, view_of(buf_a_), true, true);
        if (!dispatch_pconv_rb(buf_a_, h2, w2, ga_rb2_, true, prog, huge) ||
            !dispatch_pconv_rb(buf_a_, h2, w2, ga_rb3_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a stage 2"; return false;
        }
        if (!stage_sync(240, 295, "Analyzing image (3 of 4)...")) return false;

        uint32_t h3 = h2 / 2u, w3 = w2 / 2u;
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h3 * w3 * 384u * 2u)) { err = "GPU out of memory in g_a stage 3"; return false; }
        dispatch_conv2x2_down(view_of(buf_a_), h2, w2, 192u, ga_d2_, view_of(buf_b_), true, true);
        for (size_t k = 0; k < ga_rbm_.size(); ++k) {
            if (!dispatch_pconv_rb(buf_b_, h3, w3, ga_rbm_[k], true, prog, huge)) {
                flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a stage 3"; return false;
            }
            if (k == 1 && !stage_sync(295, 350, "Analyzing image (4 of 4)...")) return false;
        }

        uint32_t h4 = h3 / 2u, w4 = w3 / 2u;
        if (!ensure_gpu_buf(y_gpu_, (uint64_t)h4 * w4 * 320u * 4u)) { err = "GPU out of memory for latent buffer"; return false; }
        dispatch_conv2x2_down(view_of(buf_b_), h3, w3, 384u, ga_d3_, view_of(y_gpu_), true, false);
        return true;
    }

    void gpu_h_a(uint32_t Hy, uint32_t Wy, std::vector<float>& z_cpu) {
        uint64_t y_bytes = (uint64_t)Hy * Wy * 320u * 4u;
        ensure_gpu_buf(buf_a_, y_bytes);
        barrier_compute_to_transfer();
        VkBufferCopy cp = {0, 0, y_bytes};
        vk_.CmdCopyBuffer(cur_cmd_, y_gpu_.buf, buf_a_.buf, 1, &cp);
        barrier_transfer_to_compute();

        dispatch_pconv_rb(buf_a_, Hy, Wy, ha_rb0_, false);
        uint32_t h1 = Hy / 2u, w1 = Wy / 2u;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 256u * 4u);
        dispatch_conv2x2_down(view_of(buf_a_), Hy, Wy, 320u, ha_d1_, view_of(buf_b_), false, false);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb1_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb2_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb3_, false);

        uint32_t h2 = h1 / 2u, w2 = w1 / 2u;
        ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 256u * 4u);
        dispatch_conv2x2_down(view_of(buf_b_), h1, w1, 256u, ha_d2_, view_of(buf_a_), false, false);

        z_cpu.resize((size_t)h2 * w2 * 256u);
        readback_from_gpu(buf_a_, z_cpu.data(), (uint64_t)z_cpu.size() * 4u);
    }

    void gpu_h_s(const std::vector<float>& z_hat, uint32_t Hz, uint32_t Wz) {
        ensure_gpu_buf(buf_a_, (uint64_t)Hz * Wz * 256u * 4u);
        upload_to_gpu(buf_a_, z_hat.data(), (uint64_t)z_hat.size() * 4u);

        uint32_t h1 = Hz * 2u, w1 = Wz * 2u;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 256u * 4u);
        dispatch_deconv2x2_up(view_of(buf_a_), Hz, Wz, 256u, hs_u0_, view_of(buf_b_), false, false);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb0_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb1_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb2_, false);

        uint32_t h2 = h1 * 2u, w2 = w1 * 2u;
        ensure_gpu_buf(common_g_, (uint64_t)h2 * w2 * 640u * 4u);
        dispatch_deconv2x2_up(view_of(buf_b_), h1, w1, 640u, hs_u1_, view_of(common_g_), false, false);
        dispatch_pconv_rb(common_g_, h2, w2, hs_rb3_, false);
    }

    bool gpu_g_s_to_u8(VkGpuBuf& y_hat_buf, uint32_t Hy, uint32_t Wy,
                       uint32_t orig_w, uint32_t orig_h, bool output_bgra, uint8_t* out_rgba, std::string& err) {
        const bool prog = has_progress_cb();
        const bool huge = ((uint64_t)Hy * 16u * Wy * 16u >= 10000000ull);
        auto stage_sync = [&](int32_t pm, int32_t cap, const char* lbl) -> bool {
            if (prog || huge) flush_and_wait();
            if (prog && !report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
            return true;
        };

        uint32_t h3 = Hy * 2u, w3 = Wy * 2u;
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h3 * w3 * 384u * 2u)) { err = "GPU out of memory in g_s stage 1"; return false; }
        dispatch_deconv2x2_up(view_of(y_hat_buf), Hy, Wy, 384u, gs_u0_, view_of(buf_b_), false, true);
        for (size_t k = 0; k < gs_rbm_.size(); ++k) {
            if (!dispatch_pconv_rb(buf_b_, h3, w3, gs_rbm_[k], true, prog, huge)) {
                flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s stage 1"; return false;
            }
            if (k == 1 && !stage_sync(705, 755, "Reconstructing image (2 of 4)...")) return false;
        }
        if (!stage_sync(755, 860, "Reconstructing image (3 of 4)...")) return false;

        uint32_t h2 = h3 * 2u, w2 = w3 * 2u;
        if (!ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 192u * 2u)) { err = "GPU out of memory in g_s stage 3"; return false; }
        dispatch_deconv2x2_up(view_of(buf_b_), h3, w3, 192u, gs_u1_, view_of(buf_a_), true, true);
        if (!dispatch_pconv_rb(buf_a_, h2, w2, gs_rb0_, true, prog, huge) ||
            !dispatch_pconv_rb(buf_a_, h2, w2, gs_rb1_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s stage 3"; return false;
        }
        if (!stage_sync(860, 980, "Reconstructing image (4 of 4)...")) return false;

        uint32_t h1 = h2 * 2u, w1 = w2 * 2u;
        if (huge) {
            // Release old stage-1 buf_b_ before allocating full-res stage-4 buf_b_ (saves ~1 GB VRAM!)
            if (buf_b_.buf) { retired_.push_back(buf_b_); buf_b_ = {}; }
            destroy_retired();
        }
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 96u * 2u)) { err = "GPU out of memory in g_s stage 4"; return false; }
        dispatch_deconv2x2_up(view_of(buf_a_), h2, w2, 96u, gs_u2_, view_of(buf_b_), true, true);
        if (huge) {
            // Free buf_a_ + huge pack_buf_ (~3 GB VRAM!) before gs_rb2 allocates tmp_n1_buf_!
            flush_and_wait();
            if (buf_a_.buf)    { retired_.push_back(buf_a_);    buf_a_ = {}; }
            if (pack_buf_.buf) { retired_.push_back(pack_buf_); pack_buf_ = {}; }
            destroy_retired();
        }
        if (!dispatch_pconv_rb(buf_b_, h1, w1, gs_rb2_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s rb2"; return false;
        }
        if (huge && !stage_sync(920, 980, "Reconstructing image (4 of 4)...")) return false;
        if (!dispatch_pconv_rb(buf_b_, h1, w1, gs_rb3_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s rb3"; return false;
        }

        uint32_t Hp = h1 * 2u, Wp = w1 * 2u;
        uint32_t pad_l = (Wp - orig_w) / 2u, pad_t = (Hp - orig_h) / 2u;
        uint64_t out_bytes = (uint64_t)orig_w * orig_h * 4u;
        if (!ensure_gpu_buf(rgba_out_buf_, out_bytes)) { err = "GPU out of memory for output buffer"; return false; }

        PCDeconv4 dp = {h1, w1, orig_w, orig_h, pad_l, pad_t, output_bgra ? 1u : 0u};
        dispatch(p_deconv4_, {view_of(buf_b_), gs_cl_w_, gs_cl_b_, view_of(rgba_out_buf_)}, dp, (Wp + 15u) / 16u, (Hp + 7u) / 8u);
        readback_from_gpu(rgba_out_buf_, out_rgba, out_bytes);
        return true;
    }

public:
    // ---- Top-Level Overlapped Vulkan CoopMatrix Encode ----
    bool encode(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride,
                EncodedStreams& out, std::string& err) override {
        StageProfiler prof("VULKAN-v2.5-ENCODE");
        const uint32_t p = 256u;
        uint32_t Hp = (h + p - 1u) / p * p;
        uint32_t Wp = (w + p - 1u) / p * p;
        uint32_t Hy = Hp / 16u, Wy = Wp / 16u;
        uint32_t H2 = Hy / 2u,  W2 = Wy / 2u;
        uint32_t H4 = Hy / 4u,  W4 = Wy / 4u;
        uint32_t Hz = H4,       Wz = W4;

        if (!report_progress(1, 135, "Analyzing image (1 of 4)...")) { err = "Cancelled by user"; return false; }
        if (!gpu_g_a(rgb, w, h, stride, Hp, Wp, err)) return false;
        if (prof.on) { flush_and_wait(); prof.mark("g_a"); }

        std::vector<float> z_cpu;
        gpu_h_a(Hy, Wy, z_cpu);
        prof.mark("h_a+rb");
        const bool huge_vram = ((uint64_t)Hp * Wp >= 24000000ull);
        auto release_vk = [&](VkGpuBuf& b) {
            if (b.buf) { retired_.push_back(b); b = {}; }
        };
        if (huge_vram) {
            release_vk(rgb_in_buf_); release_vk(tmp_n1_buf_); release_vk(buf_b_); release_vk(pack_buf_);
            destroy_retired();
        }
        if (!report_progress(350, 375, "Encoding hyperprior...")) { err = "Cancelled by user"; return false; }

        enc_z_.clear();
        enc_z_.reserve(z_cpu.size());
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = round_even_i32(z_cpu[(size_t)m * 256u + c] - m_.means_hyper[c]);
                enc_z_.encode_symbol(q, c, m_.cdf_z);
                z_cpu[(size_t)m * 256u + c] = (float)q + m_.means_hyper[c];
            }
        }
        out.z_stream = enc_z_.flush(m_.cdf_z);
        out.shape_h = Hz; out.shape_w = Wz; out.pad_h = Hp; out.pad_w = Wp;
        prof.mark("z_rans");

        gpu_h_s(z_cpu, Hz, Wz);
        if (prof.on) { flush_and_wait(); prof.mark("h_s"); }
        if (!report_progress(375, 430, "Encoding coarse context...")) {
            flush_and_wait(); err = "Cancelled by user"; return false;
        }

        uint32_t total_syms = Hy * Wy * 320u;
        if (!ensure_gpu_buf(y_s2_g_,     (uint64_t)H2 * W2 * 320u * 4u) ||
            !ensure_gpu_buf(y_s1_g_,     (uint64_t)H4 * W4 * 320u * 4u) ||
            !ensure_gpu_buf(ctx_next_g_, (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_out_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_new_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(yhat_s1_g_,  (uint64_t)H4 * W4 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_s2_g_,  (uint64_t)H2 * W2 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_g_,     (uint64_t)Hy * Wy * 320u * 4u) ||
            !ensure_gpu_buf(buf_a_,      (uint64_t)Hy * Wy * 960u * 4u) ||
            !ensure_gpu_buf(enc_yq_g_,   (uint64_t)total_syms * sizeof(int16_t)) ||
            !ensure_gpu_buf(enc_sidx_g_, (uint64_t)total_syms * sizeof(uint8_t))) {
            flush_and_wait(); err = "GPU out of memory for HPCM context buffers"; return false;
        }

        {
            PCExt ep = {Hy, Wy};
            dispatch(p_exts1_, {view_of(common_g_), view_of(ctx_next_g_)}, ep, (H4 * W4 * 160u + 255u) / 256u, 1, 1, false);
            dispatch(p_exty_,  {view_of(y_gpu_), view_of(y_s2_g_), view_of(y_s1_g_)}, ep, (H2 * W2 * 80u + 255u) / 256u, 1, 1, true);
            dispatch_zero(yhat_s1_g_, (uint64_t)H4 * W4 * 320u * 4u);
        }

        uint32_t cur_off = 0;
        auto emit_enc_step = [&](VkGpuBuf& ctx_b, VkGpuBuf& y_b, VkGpuBuf& yh_b,
                                 uint32_t H, uint32_t W, uint32_t mode, uint32_t step) {
            uint32_t activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
            uint32_t cnt = H * W * activeC;
            PCEncStep sp = {H, W, mode, step, cur_off};
            dispatch(p_encstep_, {view_of(ctx_b), view_of(y_b), scale_tbl_, view_of(yh_b), view_of(enc_yq_g_), view_of(enc_sidx_g_)},
                     sp, (cnt / 4u + 255u) / 256u);
            cur_off += cnt;
        };

        // s1 (2 steps)
        emit_enc_step(ctx_next_g_, y_s1_g_, yhat_s1_g_, H4, W4, 0u, 0u);
        dispatch_adaptor(ctx_next_g_, yhat_s1_g_, H4 * W4, adp_s1_[0], buf_a_);
        dispatch_spatial_prior(buf_a_, H4, W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_[0], ctx_out_g_);
        dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H4, W4, attn_s1_, ctx_new_g_);
        emit_enc_step(ctx_out_g_, y_s1_g_, yhat_s1_g_, H4, W4, 0u, 1u);

        // s1 -> s2
        {
            PCExt tp = {Hy, Wy};
            dispatch(p_tr12_, {view_of(ctx_new_g_), view_of(yhat_s1_g_), view_of(common_g_), view_of(ctx_out_g_), view_of(yhat_s2_g_)},
                     tp, (H2 * W2 * 80u + 255u) / 256u);
            dispatch_qlinear(view_of(ctx_out_g_), H2 * W2, ctx0_, view_of(ctx_next_g_));
        }

        // s2 (3 steps)
        for (uint32_t step = 0; step < 3u; ++step) {
            dispatch_adaptor(ctx_next_g_, yhat_s2_g_, H2 * W2, adp_s2_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, H2, W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_[step + 1], ctx_out_g_);
            dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H2, W2, attn_s2_, ctx_new_g_);
            std::swap(ctx_next_g_, ctx_new_g_);
            emit_enc_step(ctx_out_g_, y_s2_g_, yhat_s2_g_, H2, W2, 1u, step);
        }

        // s2 -> s3
        {
            PCExt tp = {Hy, Wy};
            dispatch(p_tr23_, {view_of(ctx_next_g_), view_of(yhat_s2_g_), view_of(common_g_), view_of(ctx_out_g_), view_of(yhat_g_)},
                     tp, (Hy * Wy * 80u + 255u) / 256u);
            dispatch_qlinear(view_of(ctx_out_g_), Hy * Wy, ctx1_, view_of(ctx_next_g_));
        }
        if (prof.on) { flush_and_wait(); prof.mark("s1+s2+trans"); }

        uint64_t rb_sidx_base = align256((uint64_t)total_syms * sizeof(int16_t));
        uint64_t rb_total = rb_sidx_base + (uint64_t)total_syms * sizeof(uint8_t);
        if (!alloc_buf(staging_rb_, rb_total, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
            flush_and_wait(); err = "Out of host/GPU memory for readback buffer"; return false;
        }

        auto kickoff_enc_slice = [&](uint32_t slice_off, uint32_t slice_cnt) -> int {
            barrier_compute_to_transfer();
            VkBufferCopy c1 = {(uint64_t)slice_off * 2u, (uint64_t)slice_off * 2u, (uint64_t)slice_cnt * 2u};
            VkBufferCopy c2 = {(uint64_t)slice_off, rb_sidx_base + (uint64_t)slice_off, (uint64_t)slice_cnt};
            vk_.CmdCopyBuffer(cur_cmd_, enc_yq_g_.buf,   staging_rb_.buf, 1, &c1);
            vk_.CmdCopyBuffer(cur_cmd_, enc_sidx_g_.buf, staging_rb_.buf, 1, &c2);
            barrier_transfer_to_host();
            return submit_async();
        };

        auto launch_s3_enc = [&](uint32_t step, uint32_t& out_off, uint32_t& out_cnt) -> int {
            out_off = cur_off;
            dispatch_adaptor(ctx_next_g_, yhat_g_, Hy * Wy, adp_s3_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_[step + 4], ctx_out_g_);
            if (prof.on) { flush_and_wait(); prof.mark("s3_sp_gpu"); }
            if (step < 5u) {
                dispatch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
                if (prof.on) { flush_and_wait(); prof.mark("s3_attn_gpu"); }
            }
            emit_enc_step(ctx_out_g_, y_gpu_, yhat_g_, Hy, Wy, 2u, step);
            out_cnt = cur_off - out_off;
            return kickoff_enc_slice(out_off, out_cnt);
        };

        auto rans_slice = [&](uint32_t off, uint32_t cnt) {
            const int16_t* yq_p = reinterpret_cast<const int16_t*>(staging_rb_.mapped) + off;
            const uint8_t* si_p = staging_rb_.mapped + rb_sidx_base + off;
            for (uint32_t i = 0; i < cnt; ++i) {
                enc_y_.encode_symbol((int32_t)yq_p[i], (int32_t)si_p[i], m_.cdf_y);
            }
        };

        enc_y_.clear();
        enc_y_.reserve(total_syms);
        uint32_t prev_off = 0, prev_cnt = cur_off;
        int prev_slot = kickoff_enc_slice(prev_off, prev_cnt);

        if (has_progress_cb()) {
            // Wait for s1+s2 completion before launching s3 so timestamps are exact & cancel is instant!
            wait_slot(prev_slot);
            rans_slice(prev_off, prev_cnt);
            if (!report_progress(430, 525, "Encoding context (1 of 6)...")) {
                destroy_retired(); up_cursor_ = 0;
                err = "Cancelled by user"; return false;
            }
            static constexpr const char* kEncNext[6] = {
                "Encoding context (2 of 6)...", "Encoding context (3 of 6)...",
                "Encoding context (4 of 6)...", "Encoding context (5 of 6)...",
                "Encoding context (6 of 6)...", "Finalizing bitstream..."
            };
            static constexpr int32_t kEncPm[6]  = { 525, 620, 715, 810, 905, 975 };
            static constexpr int32_t kEncCap[6] = { 620, 715, 810, 905, 975, 995 };
            uint32_t s_off = 0, s_cnt = 0;
            int s_slot = launch_s3_enc(0u, s_off, s_cnt);
            for (uint32_t step = 0; step < 6u; ++step) {
                wait_slot(s_slot); // GPU just finished `step` -> 0 steps in flight!
                if (!report_progress(kEncPm[step], kEncCap[step], kEncNext[step])) {
                    destroy_retired(); up_cursor_ = 0;
                    err = "Cancelled by user"; return false;
                }
                uint32_t cur_s_off = s_off, cur_s_cnt = s_cnt;
                if (step + 1u < 6u) s_slot = launch_s3_enc(step + 1u, s_off, s_cnt);
                rans_slice(cur_s_off, cur_s_cnt); // Overlapped 100% with GPU running next step!
            }
        } else {
            for (uint32_t step = 0; step < 6u; ++step) {
                uint32_t step_off = 0, step_cnt = 0;
                int cur_slot = launch_s3_enc(step, step_off, step_cnt);
                wait_slot(prev_slot);
                rans_slice(prev_off, prev_cnt);
                prev_off = step_off; prev_cnt = step_cnt; prev_slot = cur_slot;
            }
            wait_slot(prev_slot);
            rans_slice(prev_off, prev_cnt);
        }

        if (huge_vram) {
            release_vk(buf_a_); release_vk(buf_b_); release_vk(tmp_n1_buf_); release_vk(tmp2_buf_);
            release_vk(q_i8_buf_); release_vk(y_gpu_); release_vk(yhat_g_); release_vk(common_g_);
            release_vk(ctx_next_g_); release_vk(ctx_out_g_); release_vk(ctx_new_g_);
            release_vk(enc_yq_g_); release_vk(enc_sidx_g_);
        }
        destroy_retired();
        up_cursor_ = 0;
        out.y_stream = enc_y_.flush(m_.cdf_y);
        prof.mark("y_rans_tail+flush");
        prof.dump();
        return true;
    }

    // ---- Top-Level Overlapped Vulkan CoopMatrix Decode ----
    bool decode(const uint8_t* z_data, size_t z_len,
                const uint8_t* y_data, size_t y_len,
                uint32_t orig_w, uint32_t orig_h,
                uint32_t shape_w, uint32_t shape_h,
                bool output_bgra,
                std::vector<uint8_t>& out_rgba, std::string& err) override {
        StageProfiler prof("VULKAN-v2.5-DECODE");
        uint32_t Hz = shape_h, Wz = shape_w;
        uint32_t Hy = Hz * 4u, Wy = Wz * 4u;
        uint32_t H2 = Hy / 2u, W2 = Wy / 2u;
        uint32_t H4 = Hz,      W4 = Wz;

        const bool huge_vram = ((uint64_t)Hy * 16u * Wy * 16u >= 24000000ull);
        auto release_vk = [&](VkGpuBuf& b) {
            if (b.buf) { retired_.push_back(b); b = {}; }
        };
        if (huge_vram) {
            release_vk(buf_b_); release_vk(tmp_n1_buf_); release_vk(pack_buf_);
            release_vk(rgb_in_buf_); release_vk(rgba_out_buf_);
            destroy_retired();
        }
        if (!report_progress(1, 20, "Decoding hyperprior...")) { err = "Cancelled by user"; return false; }
        dec_z_.set_stream(z_data, z_len);
        std::vector<float> z_hat((size_t)Hz * Wz * 256u);
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = dec_z_.decode_symbol(c, m_.cdf_z);
                z_hat[(size_t)m * 256u + c] = (float)q + m_.means_hyper[c];
            }
        }
        prof.mark("z_rans");

        gpu_h_s(z_hat, Hz, Wz);
        if (prof.on) { flush_and_wait(); prof.mark("h_s"); }
        if (has_progress_cb()) {
            flush_and_wait();
            if (!report_progress(20, 70, "Decoding coarse context...")) { err = "Cancelled by user"; return false; }
        }

        uint32_t max_step_syms = Hy * Wy * 40u;
        if (!ensure_gpu_buf(ctx_next_g_, (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_out_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_new_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(yhat_s1_g_,  (uint64_t)H4 * W4 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_s2_g_,  (uint64_t)H2 * W2 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_g_,     (uint64_t)Hy * Wy * 320u * 4u) ||
            !ensure_gpu_buf(buf_a_,      (uint64_t)Hy * Wy * 960u * 4u) ||
            !ensure_gpu_buf(dec_sidx_g_, (uint64_t)max_step_syms * sizeof(uint8_t)) ||
            !ensure_gpu_buf(dec_yq_g_,   (uint64_t)max_step_syms * sizeof(int16_t)) ||
            !alloc_buf(staging_rb_, std::max<uint64_t>((uint64_t)orig_w * orig_h * 4u, (uint64_t)max_step_syms),
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
            flush_and_wait(); err = "GPU out of memory for decode buffers"; return false;
        }

        h_yq_.resize(max_step_syms);
        dec_y_.set_stream(y_data, y_len);

        auto kickoff_sidx = [&](VkGpuBuf& ctx_b, uint32_t H, uint32_t W, uint32_t mode, uint32_t step, uint32_t& out_cnt) -> int {
            uint32_t activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
            out_cnt = H * W * activeC;
            PCStep gp = {H, W, mode, step};
            dispatch(p_gathsidx_, {view_of(ctx_b), scale_tbl_, view_of(dec_sidx_g_)}, gp, (out_cnt / 4u + 255u) / 256u);
            return kickoff_readback(dec_sidx_g_, out_cnt);
        };

        auto finish_rans_and_scatter = [&](int s_slot, uint32_t cnt, VkGpuBuf& ctx_b,
                                           VkGpuBuf& yh_b, uint32_t H, uint32_t W, uint32_t mode, uint32_t step) {
            wait_slot(s_slot);
            const uint8_t* si = staging_rb_.mapped;
            for (uint32_t i = 0; i < cnt; ++i) {
                h_yq_[i] = (int16_t)dec_y_.decode_symbol((int32_t)si[i], m_.cdf_y);
            }
            upload_to_gpu(dec_yq_g_, h_yq_.data(), (uint64_t)cnt * sizeof(int16_t));
            PCStep sp = {H, W, mode, step};
            dispatch(p_scatyq_, {view_of(dec_yq_g_), view_of(ctx_b), view_of(yh_b)}, sp, (cnt / 4u + 255u) / 256u);
        };

        // --- Scale 1 ---
        {
            PCExt ep = {Hy, Wy};
            dispatch(p_exts1_, {view_of(common_g_), view_of(ctx_next_g_)}, ep, (H4 * W4 * 160u + 255u) / 256u);
            dispatch_zero(yhat_s1_g_, (uint64_t)H4 * W4 * 320u * 4u);
        }
        uint32_t cnt0 = 0;
        int s0 = kickoff_sidx(ctx_next_g_, H4, W4, 0u, 0u, cnt0);
        if (no_overlap_) wait_slot(s0);
        finish_rans_and_scatter(s0, cnt0, ctx_next_g_, yhat_s1_g_, H4, W4, 0u, 0u);

        dispatch_adaptor(ctx_next_g_, yhat_s1_g_, H4 * W4, adp_s1_[0], buf_a_);
        dispatch_spatial_prior(buf_a_, H4, W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_[0], ctx_out_g_);
        uint32_t cnt1 = 0;
        int s1 = kickoff_sidx(ctx_out_g_, H4, W4, 0u, 1u, cnt1);
        if (no_overlap_) {
            finish_rans_and_scatter(s1, cnt1, ctx_out_g_, yhat_s1_g_, H4, W4, 0u, 1u);
            dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H4, W4, attn_s1_, ctx_new_g_);
        } else {
            dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H4, W4, attn_s1_, ctx_new_g_);
            submit_async();
            finish_rans_and_scatter(s1, cnt1, ctx_out_g_, yhat_s1_g_, H4, W4, 0u, 1u);
        }

        // --- s1 -> s2 ---
        {
            PCExt tp = {Hy, Wy};
            dispatch(p_tr12_, {view_of(ctx_new_g_), view_of(yhat_s1_g_), view_of(common_g_), view_of(ctx_out_g_), view_of(yhat_s2_g_)},
                     tp, (H2 * W2 * 80u + 255u) / 256u);
            dispatch_qlinear(view_of(ctx_out_g_), H2 * W2, ctx0_, view_of(ctx_next_g_));
        }

        // --- Scale 2 ---
        for (uint32_t step = 0; step < 3u; ++step) {
            if (is_cancelled()) { flush_and_wait(); err = "Cancelled by user"; return false; }
            dispatch_adaptor(ctx_next_g_, yhat_s2_g_, H2 * W2, adp_s2_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, H2, W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_[step + 1], ctx_out_g_);
            uint32_t cnt = 0;
            int ss = kickoff_sidx(ctx_out_g_, H2, W2, 1u, step, cnt);
            if (no_overlap_) {
                finish_rans_and_scatter(ss, cnt, ctx_out_g_, yhat_s2_g_, H2, W2, 1u, step);
                dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H2, W2, attn_s2_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
            } else {
                dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H2, W2, attn_s2_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
                submit_async();
                finish_rans_and_scatter(ss, cnt, ctx_out_g_, yhat_s2_g_, H2, W2, 1u, step);
            }
        }

        // --- s2 -> s3 ---
        {
            PCExt tp = {Hy, Wy};
            dispatch(p_tr23_, {view_of(ctx_next_g_), view_of(yhat_s2_g_), view_of(common_g_), view_of(ctx_out_g_), view_of(yhat_g_)},
                     tp, (Hy * Wy * 80u + 255u) / 256u);
            dispatch_qlinear(view_of(ctx_out_g_), Hy * Wy, ctx1_, view_of(ctx_next_g_));
        }
        if (prof.on) { flush_and_wait(); prof.mark("s1+s2+trans"); }

        // --- Scale 3 (overlapped GPU cross_attn + CPU rANS!) ---
        if (!report_progress(70, 170, "Decoding context (1 of 6)...")) {
            flush_and_wait(); err = "Cancelled by user"; return false;
        }
        static constexpr const char* kDecSteps[6] = {
            "Decoding context (2 of 6)...", "Decoding context (3 of 6)...",
            "Decoding context (4 of 6)...", "Decoding context (5 of 6)...",
            "Decoding context (6 of 6)...", "Reconstructing image (1 of 4)..."
        };
        static constexpr int32_t kDecPm[6]  = { 170, 270, 370, 470, 570, 650 };
        static constexpr int32_t kDecCap[6] = { 270, 370, 470, 570, 650, 705 };
        for (uint32_t step = 0; step < 6u; ++step) {
            dispatch_adaptor(ctx_next_g_, yhat_g_, Hy * Wy, adp_s3_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_[step + 4], ctx_out_g_);
            if (prof.on) { flush_and_wait(); prof.mark("s3_sp_gpu"); }

            uint32_t cnt = 0;
            int ss = kickoff_sidx(ctx_out_g_, Hy, Wy, 2u, step, cnt);
            if (no_overlap_) {
                finish_rans_and_scatter(ss, cnt, ctx_out_g_, yhat_g_, Hy, Wy, 2u, step);
                if (step < 5u) {
                    dispatch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                    std::swap(ctx_next_g_, ctx_new_g_);
                }
            } else {
                if (step < 5u) {
                    dispatch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                    std::swap(ctx_next_g_, ctx_new_g_);
                    submit_async();
                }
                finish_rans_and_scatter(ss, cnt, ctx_out_g_, yhat_g_, Hy, Wy, 2u, step);
            }
            if (prof.on) { flush_and_wait(); prof.mark("s3_attn+rans_ovl"); }
            if (!report_progress(kDecPm[step], kDecCap[step], kDecSteps[step])) {
                flush_and_wait(); err = "Cancelled by user"; return false;
            }
        }

        if (huge_vram) {
            flush_and_wait();
            release_vk(common_g_); release_vk(ctx_next_g_); release_vk(ctx_out_g_); release_vk(ctx_new_g_);
            release_vk(yhat_s1_g_); release_vk(yhat_s2_g_); release_vk(tmp2_buf_); release_vk(q_i8_buf_);
            release_vk(dec_sidx_g_); release_vk(dec_yq_g_);
            destroy_retired();
        }
        out_rgba.resize((size_t)orig_w * orig_h * 4u);
        if (!gpu_g_s_to_u8(yhat_g_, Hy, Wy, orig_w, orig_h, output_bgra, out_rgba.data(), err)) return false;
        if (huge_vram) {
            release_vk(buf_a_); release_vk(buf_b_); release_vk(tmp_n1_buf_); release_vk(pack_buf_);
            release_vk(yhat_g_); release_vk(rgba_out_buf_);
            destroy_retired();
        }
        report_progress(980, 995, "Saving decoded image...");
        prof.mark("g_s+u8_rb");
        prof.dump();
        return true;
    }

private:
    const HpcmModel& m_;
    std::string dev_name_;
    VkApi vk_;
    VkInstance inst_ = nullptr;
    VkPhysicalDevice pd_ = nullptr;
    VkDevice dev_ = nullptr;
    VkQueue queue_ = nullptr;
    uint32_t qfam_ = 0;
    VkPhysicalDeviceMemoryProperties mem_props_ = {};
    CoopShape shape_ = CoopShape::NONE;
    bool is_uma_ = false, req_sg_supported_ = false, full_sg_supported_ = false, no_overlap_ = false;
    int tile_mode_ = 0;
    uint64_t max_dev_local_heap_ = 0;

    VkCommandPool pool_[2] = {0, 0};
    VkCommandBuffer cmd_[2] = {nullptr, nullptr};
    VkFence fence_[2] = {0, 0};
    bool slot_pending_[2] = {false, false};
    int cur_slot_ = 0;
    VkCommandBuffer cur_cmd_ = nullptr;

    VkDescriptorSetLayout desc_layout_ = 0;
    VkPipelineLayout      pipe_layout_ = 0;
    VkPipelineCache       pipe_cache_  = 0;
    std::vector<VkPipeline> all_pipelines_;
    VkPipeline p_q64_ = 0, p_q256_ = 0, p_gemm64_ = 0, p_gemm64x128_ = 0, p_gemm128_ = 0;
    VkPipeline p_im2colq_ = 0, p_mergeq_ = 0, p_pack2q_ = 0, p_unpack2_ = 0;
    VkPipeline p_cat960q_ = 0, p_dw960q_ = 0, p_conv4_ = 0, p_deconv4_ = 0, p_attn_ = 0;
    VkPipeline p_exts1_ = 0, p_exty_ = 0, p_tr12_ = 0, p_tr23_ = 0;
    VkPipeline p_encstep_ = 0, p_gathsidx_ = 0, p_scatyq_ = 0, p_zero_ = 0;

    // Weights
    VkGpuBuf weight_buf_;
    VkBufView ga_c0_w_, ga_c0_b_, gs_cl_w_, gs_cl_b_, scale_tbl_;
    VkBufView adapt_[10];
    VkPConvRB ga_rb0_, ga_rb1_, ga_rb2_, ga_rb3_;
    std::vector<VkPConvRB> ga_rbm_;
    VkQLinear ga_d1_, ga_d2_, ga_d3_;
    VkQLinear gs_u0_, gs_u1_, gs_u2_;
    std::vector<VkPConvRB> gs_rbm_;
    VkPConvRB gs_rb0_, gs_rb1_, gs_rb2_, gs_rb3_;
    VkPConvRB ha_rb0_, ha_rb1_, ha_rb2_, ha_rb3_;
    VkQLinear ha_d1_, ha_d2_;
    VkQLinear hs_u0_, hs_u1_;
    VkPConvRB hs_rb0_, hs_rb1_, hs_rb2_, hs_rb3_;
    std::vector<VkDWConvRB> sp12_b1_, sp12_b2_, sp3_b1_, sp3_b2_;
    VkQLinear sp12_out_, sp3_out_;
    VkQLinear adp_s1_[1], adp_s2_[3], adp_s3_[6];
    VkCrossAttn attn_s1_, attn_s2_, attn_s3_;
    VkQLinear ctx0_, ctx1_;

    // Scratch & staging
    std::vector<VkGpuBuf> retired_;
    uint64_t up_cursor_ = 0;
    VkGpuBuf staging_up_, staging_rb_;
    VkGpuBuf q_i8_buf_, q_sc_buf_, q_mn_buf_;
    VkGpuBuf pack_buf_, tmp_n1_buf_, tmp2_buf_, rgb_in_buf_, rgba_out_buf_;
    VkGpuBuf buf_a_, buf_b_, y_gpu_, y_s2_g_, y_s1_g_, common_g_;
    VkGpuBuf attn_q_, attn_k_, attn_v_, attn_o_;
    VkGpuBuf ctx_next_g_, ctx_out_g_, ctx_new_g_, yhat_g_, yhat_s1_g_, yhat_s2_g_;
    VkGpuBuf enc_yq_g_, enc_sidx_g_, dec_sidx_g_, dec_yq_g_;

    std::vector<int16_t> h_yq_;
    FastRansEncoder enc_z_, enc_y_;
    FastRansDecoder dec_z_, dec_y_;
};

} // namespace

std::unique_ptr<HpcmBackend> create_gpu_vulkan_backend(const HpcmModel& model, std::string& err) {
    auto b = std::make_unique<HpcmGpuVulkanBackend>(model);
    if (!b->init(err)) return nullptr;
    return b;
}

} // namespace hpcm
