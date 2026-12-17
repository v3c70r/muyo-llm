#pragma once

#include "DescriptorHeapService.h"
#include "RenderGraph/RenderGraphBuilder.h"
#include "VkRenderDevice.h"

namespace muyo_llm
{
/// The device this host owns.
///
/// Muyo #324 removed the process-wide `VkRenderDevice` and `VkMemoryAllocator`; `HeadlessContext` now
/// constructs and owns both and publishes the device here for the graph services, the smoke test and
/// the node code. The many `GetRenderDevice()` sites this replaces all called the same object, so one
/// handle is the direct replacement; it goes away when a mode owns its own context.
/// @return The current context's device, or nullptr before `HeadlessContext` is constructed.
inline Muyo::VkRenderDevice*& RenderDeviceHandle()
{
    static Muyo::VkRenderDevice* pDevice = nullptr;
    return pDevice;
}

/// The heap every graph built in this process shares.
///
/// Muyo's graph path is descriptor-heap-only since B1b: `RenderGraphServices::descriptorHeap` is
/// required and the descriptor-set allocator is no longer a graph service. The service is device-scoped
/// and must outlive every builder, so `HeadlessContext` owns it and publishes the address here rather
/// than making each call site reach for a global of its own.
/// @return The current context's heap service, or nullptr before `HeadlessContext` is constructed.
inline Muyo::DescriptorHeapService*& DescriptorHeapServiceHandle()
{
    static Muyo::DescriptorHeapService* pHeap = nullptr;
    return pHeap;
}

/// The allocator every graph built in this process shares.
///
/// The allocator is the graph's mechanism for creating declared resources (#272): `muyo_device`'s
/// VMA-backed `VkGraphResourceAllocator` is the implementation this consumer uses. The device owns the
/// memory it allocates from, so `HeadlessContext` owns the allocator and publishes the address for the
/// same reason it publishes the heap, and both disappear when the device layer is injected (#53).
/// @return The current context's allocator, or nullptr before `HeadlessContext` is constructed.
inline Muyo::RenderGraph::IGraphResourceAllocator*& GraphResourceAllocatorHandle()
{
    static Muyo::RenderGraph::IGraphResourceAllocator* pAllocator = nullptr;
    return pAllocator;
}

/// The services a RenderGraph is given by construction (#53): the host owns the device, the resource
/// allocator and the descriptor heap, so they are passed in rather than looked up inside the graph.
///
/// This is the constructor Muyo's `docs/Consumers.md` means when it says the "injected, not global"
/// guarantee flips to `holds` for a consumer once it stops using the transitional
/// `RenderGraphBuilder(VkRenderDevice*)` shim. The two owned handles are still reached through the
/// process-wide accessors here, because initialising them is the host's job; what changes is that the
/// graph itself no longer reaches for a global. The engine resource manager used to be the third
/// service; Muyo #318 removed it and the allocator above replaces it.
inline Muyo::RenderGraph::RenderGraphServices GraphServices()
{
    return Muyo::RenderGraph::RenderGraphServices{.device = RenderDeviceHandle(),
                                                  .resourceAllocator = GraphResourceAllocatorHandle(),
                                                  .descriptorHeap = DescriptorHeapServiceHandle()};
}
}  // namespace muyo_llm
