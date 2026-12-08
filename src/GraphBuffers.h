#pragma once

#include "RenderGraph/RenderGraphBuilder.h"
#include "RenderGraph/RenderGraphResourceHandle.h"
#include "RenderGraph/RenderGraphResources.h"

namespace muyo_llm
{
/// Resolve a graph handle to the mutable buffer interface the host uploads to and reads back from.
///
/// Muyo's graph owns allocation policy and returns `const IGraphResource*` from `ResolveResource`
/// (#272), while `IGraphBuffer::Map` / `SetData` are the host's write/read path. The object is not
/// actually const - the allocator created it mutable and the graph only exposes it through a
/// const-qualified lookup - so the cast is sound once the kind check has established the type.
///
/// This replaces the engine `RenderResourceManager::GetResource<BufferResource>` lookup the consumer
/// used before the engine target was removed (#318). A null result means the handle names nothing the
/// graph can see, which is a declaration error in the caller rather than something to paper over.
/// @param builder Builder whose last `Build()` allocated or imported the resource.
/// @param handle  Resource handle the node and the declaration use.
/// @return The buffer, or nullptr when the handle is unknown or names another resource kind.
inline Muyo::RenderGraph::IGraphBuffer* ResolveBuffer(Muyo::RenderGraph::RenderGraphBuilder& builder,
                                                      const Muyo::RenderGraph::ResourceHandle& handle)
{
    const Muyo::RenderGraph::IGraphResource* resource = builder.ResolveResource(handle);
    if (resource == nullptr || resource->GetResourceKind() != Muyo::RenderGraph::ResourceKind::BUFFER)
    {
        return nullptr;
    }
    return const_cast<Muyo::RenderGraph::IGraphBuffer*>(static_cast<const Muyo::RenderGraph::IGraphBuffer*>(resource));
}
}  // namespace muyo_llm
