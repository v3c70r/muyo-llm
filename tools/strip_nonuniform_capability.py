#!/usr/bin/env python3
"""Remove the conservative non-uniform-indexing capabilities glslc emits for descriptor heaps.

Muyo's descriptor-heap pipeline is the graph's only binding path, and a GLSL shader indexes a
`layout(descriptor_heap)` array with an index from push data. glslang marks that index dynamically
indexed and emits `ShaderNonUniform` plus `StorageBufferArrayNonUniformIndexing`, whose Vulkan 1.2
feature `shaderStorageBufferArrayNonUniformIndexing` the device does not enable (and a consumer
cannot enable: `VkRenderDevice::CreateDevice` owns the feature chain). Muyo's own heap shaders are
Slang and reach resources through a function-local `.Handle()`, which needs neither capability.

The index here is uniform across the dispatch - it is one word of push data, the same for every
invocation - so the non-uniform semantics the capability promises are not used. Removing the two
capability lines leaves the `ResourceHeapEXT` access intact; `spirv-val --target-env vulkan1.4`
accepts the result and the shader validates against the features the device actually enables. This
is a workaround for the upstream gap recorded in docs/Findings.md, not a property of the shader.

A genuine `nonuniformEXT` index must not be stripped. glslc (shaderc v2026.4) encodes a real
non-uniform index as the capability alone, with no `OpDecorate ... NonUniform` line, so the SPIR-V
check below cannot tell the two apart. The tool therefore takes the shader source (and each included
file) as arguments and refuses when any of them calls `nonuniformEXT`; the SPIR-V decoration check
remains as a second guard.

Usage: strip_nonuniform_capability.py --dis <spirv-dis> --as <spirv-as>
                                      --source <shader> [--include <header> ...] <file.spv>
The file is rewritten in place only when a capability was present.
"""

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

REMOVED_CAPABILITIES = (
    "OpCapability StorageBufferArrayNonUniformIndexing",
    "OpCapability ShaderNonUniform",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dis", required=True, help="path to spirv-dis")
    parser.add_argument("--as", dest="assembler", required=True, help="path to spirv-as")
    parser.add_argument("--source", type=pathlib.Path, action="append", required=True,
                        help="shader source, checked for a genuine nonuniformEXT index")
    parser.add_argument("--include", type=pathlib.Path, action="append", default=[],
                        help="included shader header, checked the same way (repeatable)")
    parser.add_argument("spirv", type=pathlib.Path, help="SPIR-V file to rewrite in place")
    args = parser.parse_args()

    for path in [*args.source, *args.include]:
        source = path.read_text(encoding="utf-8")
        if re.search(r"\bnonuniformEXT\s*\(", source):
            print(f"{path}: uses nonuniformEXT; refusing to strip the capability", file=sys.stderr)
            return 1

    with tempfile.TemporaryDirectory() as tempDir:
        text = pathlib.Path(tempDir) / "module.spvasm"
        subprocess.run([args.dis, str(args.spirv), "-o", str(text)], check=True)
        lines = text.read_text(encoding="utf-8").splitlines()
        if any("NonUniform" in line and line.lstrip().startswith(("OpDecorate", "OpMemberDecorate"))
               for line in lines):
            print(f"{args.spirv}: declares non-uniform indexing; refusing to strip the capability",
                  file=sys.stderr)
            return 1
        kept = [line for line in lines if not any(capability in line for capability in REMOVED_CAPABILITIES)]
        if len(kept) == len(lines):
            return 0
        text.write_text("\n".join(kept) + "\n", encoding="utf-8")
        subprocess.run([args.assembler, "--target-env", "vulkan1.4", str(text), "-o", str(args.spirv)], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
