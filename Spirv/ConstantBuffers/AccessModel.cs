using Ruri.ShaderTools.Spirv;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// A register index expression, decomposed into
/// <c>dynamicIndex * stride + constantOffset</c>.
///
/// Compilers rarely emit a bare index. <c>(instanceId &lt;&lt; 4) | 3</c>,
/// <c>(i * 256) + 5</c> and chains of those all mean "element i of a strided
/// array, plus a fixed offset", and recognising that shape independently of how
/// it was spelled is what lets dynamically indexed arrays be rewritten at all.
///
/// When nothing recognisable is found, the whole expression becomes an opaque
/// <see cref="DynamicIndexId"/> with stride 1 — deliberately permissive, so an
/// unusual index pattern degrades to "no member matched" instead of failing the
/// entire buffer.
/// </summary>
internal sealed record SlotExpression
{
    public int ConstantRegisterOffset { get; init; }
    public uint DynamicIndexId { get; init; }
    public int DynamicIndexStride { get; init; }

    // A bitfield insert or masked shift needs a mask on the unshifted source.
    // A retained AND already implements its mask and only supplies a bound.
    public uint? IndexMask { get; init; }
    public uint? IndexMaximum { get; init; }

    // A logical byte/scalar conversion truncates the entire register expression.
    // Its period says nothing about the range of the original SSA index.
    public uint? RegisterModulus { get; init; }

    public bool IsOpaque { get; init; }
    public bool IsStatic => DynamicIndexId == 0;
}

/// <summary>
/// A parsed <c>cb._m0[register].component…</c> access, split into the register
/// slot and any trailing literal indices.
///
/// Forkable: the component-read lowering path clones a path and appends the
/// indices of a downstream <c>OpCompositeExtract</c>, turning "load the whole
/// register, then take .y" into "address .y directly".
/// </summary>
internal sealed class FlatAccessPath
{
    public uint RegisterId { get; init; }
    public uint ComponentId { get; init; }
    public SlotExpression Slot { get; set; } = new();
    public List<int> ExtraIndices { get; set; } = new();

    public FlatAccessPath Clone() => new()
    {
        RegisterId = RegisterId,
        ComponentId = ComponentId,
        Slot = Slot,
        ExtraIndices = new List<int>(ExtraIndices),
    };

    /// <summary>Fork this path with <paramref name="extra"/> appended.</summary>
    public FlatAccessPath With(ReadOnlySpan<uint> extra)
    {
        FlatAccessPath forked = Clone();
        for (int i = 0; i < extra.Length; i++)
        {
            forked.ExtraIndices.Add(checked((int)extra[i]));
        }
        return forked;
    }
}

/// <summary>
/// The result of translating a flat access through a block layout: the index
/// list to feed back into <c>OpAccessChain</c>, plus the SPIR-V type of what it
/// addresses.
///
/// Direct reads have a complete index list. For a whole matrix column
/// the list stops at the matrix and the load gathers the individual lanes.
/// </summary>
internal sealed class AccessTranslation
{
    public List<uint> Indices { get; set; } = new();
    public uint MemberTypeId { get; set; }
    public DerivedIndex? Derived { get; set; }
    public MatrixColumnRead? MatrixColumn { get; init; }
}

internal readonly record struct MatrixColumnRead(uint ScalarTypeId, int Lanes, uint ColumnIndexId);

/// <summary>
/// An element index no id holds yet: <c>(DynamicIndexId &amp; Mask) * Multiplier + Addend</c>, standing at <see cref="Position"/> of
/// the translation's indices. A flat access can stride over an array in whole multiples of its element -- eight registers
/// per light into a float4 array -- so the element it reaches is the dynamic index scaled, plus the elements the constant
/// part skips. For modular addresses the mask applies to the result instead.
/// </summary>
internal readonly record struct DerivedIndex(
    int Position,
    uint DynamicIndexId,
    uint MaskConstantId,
    int Multiplier,
    uint MultiplierConstantId,
    int Addend,
    uint AddendConstantId,
    bool MaskResult);

/// <summary>
/// An access chain the retarget stage has taken ownership of.
///
/// <see cref="Translation"/> is null for chains that took the component-read
/// path: the chain itself addresses a whole register that no single member
/// matches, so it stays as written and the lowering stage rewrites its
/// downstream extracts instead. The original path is retained precisely so that
/// stage can fork it per extract.
/// </summary>
internal sealed class RetargetedChain
{
    public uint AccessChainResultId { get; set; }
    public uint BaseVariableId { get; set; }
    public ushort InstructionOpCode { get; set; }
    public BlockRewritePlan Plan { get; set; } = null!;
    public FlatAccessPath OriginalAccessPath { get; set; } = null!;
    public AccessTranslation? Translation { get; set; }
}

/// <summary>
/// A load reading a retargeted access chain.
///
/// Holds the INSTRUCTION, never its index: the lowering stage inserts while it
/// iterates, so any cached position goes stale immediately. A handle stays valid
/// across insertions by construction.
/// </summary>
internal sealed class TrackedLoad
{
    public SpirvInstruction Instruction { get; set; } = null!;
    public uint ResultId { get; set; }
    public uint OriginalResultTypeId { get; set; }
    public bool HasComponentReaders { get; set; }
    public RetargetedChain AccessChain { get; set; } = null!;
}
