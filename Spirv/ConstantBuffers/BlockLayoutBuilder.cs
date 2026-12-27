using System.Linq;
using Ruri.ShaderTools.Spirv;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// Engine symbols → <see cref="BlockLayout"/>. Pure: knows nothing about SPIR-V,
/// produces no ids, touches no module.
///
/// Members the symbol table declares beyond the SPIR-V array's length are
/// dropped silently. That is intentional — metadata routinely describes fields a
/// given permutation never compiled in, and forcing them to fit would mean
/// either inventing padding (wrong) or abandoning the rewrite (worse: every
/// name in the buffer is lost to save a field the shader never reads).
/// </summary>
internal static class BlockLayoutBuilder
{
    // D3D11 constant buffers are bounded at 4096 float4 registers (64 KiB).
    // FXC frequently trims unread trailing rows of the final member from
    // dcl_constantbuffer cb[N] (e.g. UnityPerDraw cb[7] reading rows 0..2 of
    // unity_WorldToObject at c4..c6). A member starting within the flat array
    // may declare its full authored type up to this hardware ceiling without
    // losing its engine-bound member name.
    internal const long MaxCBufferBytes = 4096L * 16L;

    public static BlockLayout? Build(FlatBlockView block)
    {
        ConstantBufferParameter symbol = block.Symbol;

        if (block.ArrayLength is <= 0 or > 4096) return null;
        long byteCeiling = block.ArrayLength * 16L;
        var members = new List<BlockMemberLayout>();

        foreach (NumericShaderParameter numeric in symbol.AllNumericParameters.OrderBy(static p => p.Index))
        {
            BlockMemberLayout? member = TryCreateNumericMember(numeric, byteCeiling);
            if (member != null)
            {
                members.Add(member);
            }
        }

        foreach (StructParameter structSymbol in symbol.StructParameters.OrderBy(static p => p.Index))
        {
            BlockMemberLayout? member = TryCreateStructMember(structSymbol, byteCeiling);
            if (member != null)
            {
                members.Add(member);
            }
        }

        // Validate against the complete metadata before adding holes. A field
        // dropped by this permutation cannot justify shortening its storage.
        int declaredCount = symbol.MatrixParameters.Length + symbol.VectorParameters.Length + symbol.StructParameters.Length;
        bool usableSize = symbol.Size > 0 && symbol.Size % 16 == 0
            && symbol.Size <= byteCeiling && members.Count == declaredCount
            && members.All(member => member.ByteOffset <= symbol.Size - member.SpanBytes)
            && symbol.StructParameters.All(s => s.StructSize > 0
                && s.Index + (long)s.StructSize * Math.Max(1, s.ArraySize) <= symbol.Size);
        if (members.Count == 0 && !usableSize)
        {
            return null;
        }

        members.Sort(static (left, right) => left.ByteOffset.CompareTo(right.ByteOffset));
        LayoutGapFiller.FillInteriorGaps(members);

        // The stage checks the candidate size against actual reads before
        // materialising the tail and its type/index constants.
        long byteEndLong = members.Count == 0 ? 0 : members.Max(static m => m.ByteOffset + m.SpanBytes);
        if (byteEndLong > MaxCBufferBytes) return null;
        return new BlockLayout
        {
            Members = members,
            RequiredRegisterCount = (int)((byteEndLong + 15L) / 16L),
            SerializedRegisterCount = usableSize ? symbol.Size / 16 : null,
        };
    }

    private static int RequiredRegisterCount(int byteOffset, MemberShape shape)
        => (int)((byteOffset % 16 + shape.DeclaredByteSize + 15L) / 16L);

    private static BlockMemberLayout? TryCreateNumericMember(NumericShaderParameter symbol, long byteCeiling)
    {
        if (symbol.Index < 0 || symbol.Index >= byteCeiling)
        {
            return null;
        }

        MemberShape? shape = TryCreateShape(symbol);
        if (shape is null || shape.DeclaredByteSize > int.MaxValue)
        {
            return null;
        }

        return new BlockMemberLayout
        {
            Name = symbol.Name ?? string.Empty,
            ByteOffset = symbol.Index,
            IsSynthesized = false,
            Metadata = symbol,
            Shape = shape,
            RegisterOffset = symbol.Index / 16,
            RegisterCount = RequiredRegisterCount(symbol.Index, shape),
        };
    }

    private static BlockMemberLayout? TryCreateStructMember(StructParameter symbol, long byteCeiling)
    {
        bool hasMembers = symbol.VectorMembers.Length > 0 || symbol.MatrixMembers.Length > 0;
        if (symbol.Index < 0 || symbol.Index >= byteCeiling || !hasMembers)
        {
            return null;
        }

        // Children carry PARENT-relative byte offsets on the wire; rebase them to
        // struct-relative here so the access translator can reason about a struct
        // element independently of where the struct sits.
        var children = new List<BlockMemberLayout>();
        long structEnd = Math.Min(MaxCBufferBytes, (long)symbol.Index + Math.Max(symbol.StructSize, 0));

        foreach (NumericShaderParameter child in symbol.AllNumericMembers.OrderBy(static p => p.Index))
        {
            if (child.Index < symbol.Index || child.Index >= structEnd)
            {
                continue;
            }

            MemberShape? childShape = TryCreateShape(child);
            if (childShape is null || child.Index + childShape.DeclaredByteSize > MaxCBufferBytes)
            {
                // A child we cannot type means we cannot type the struct — a
                // partially-typed struct would silently mis-address every member
                // after the unknown one.
                return null;
            }

            int localOffset = child.Index - symbol.Index;
            children.Add(new BlockMemberLayout
            {
                Name = child.Name ?? string.Empty,
                ByteOffset = localOffset,
                IsSynthesized = false,
                Metadata = child,
                Shape = childShape,
                RegisterOffset = localOffset / 16,
                RegisterCount = RequiredRegisterCount(localOffset, childShape),
            });
        }

        if (children.Count == 0)
        {
            return null;
        }

        children.Sort(static (left, right) => left.ByteOffset.CompareTo(right.ByteOffset));

        // The engine packed this struct by HLSL rules: a vector that would straddle
        // a register starts at the next one, leaving a hole after the scalars before
        // it. Emitters re-derive a struct's size by summing members WITHOUT that
        // rule, so an implicit hole makes the derived array stride disagree with the
        // real one and the whole buffer is refused. Holes made explicit keep the
        // byte layout exactly as compiled and leave nothing to re-derive.
        LayoutGapFiller.FillInteriorGaps(children);

        long elementSize = children.Max(static c => c.ByteOffset + c.SpanBytes);
        if (elementSize > MaxCBufferBytes) return null;
        int arrayLength = Math.Max(symbol.ArraySize, 1);

        var shape = new MemberShape
        {
            Kind = MemberShapeKind.Struct,
            StructName = symbol.Name,
            StructByteSize = (int)elementSize,
            StructMembers = children,
            ArrayLength = arrayLength,
        };
        shape.DeclaredByteSize = arrayLength * shape.StructElementStride;
        if (shape.DeclaredByteSize > int.MaxValue) return null;

        return new BlockMemberLayout
        {
            Name = symbol.Name,
            IsSynthesized = false,
            ByteOffset = symbol.Index,
            Shape = shape,
            RegisterOffset = symbol.Index / 16,
            RegisterCount = RequiredRegisterCount(symbol.Index, shape),
        };
    }

    private static MemberShape? TryCreateShape(NumericShaderParameter symbol)
    {
        // OpTypeMatrix requires 2..4 floating-point vectors of 2..4 lanes.
        // A nonrepresentable field cannot safely be recovered as a matrix.
        if (symbol.RowCount is 0 or > 4 || symbol.ColumnCount is 0 or > 4
            || symbol.IsMatrix && (symbol.Type != ShaderParamType.Float || symbol.RowCount < 2
                || symbol.ColumnCount < 2 || symbol.Index % 16 != 0))
        {
            return null;
        }

        ScalarKind? scalarKind = TryResolveScalarKind(symbol.Type);
        if (scalarKind is null)
        {
            return null;
        }

        return new MemberShape
        {
            Kind = symbol.IsMatrix
                ? MemberShapeKind.Matrix
                : symbol.RowCount == 1 ? MemberShapeKind.Scalar : MemberShapeKind.Vector,
            ScalarKind = scalarKind.Value,
            Rows = symbol.RowCount,
            Columns = symbol.ColumnCount,
            ArrayLength = Math.Max(symbol.ArraySize, 1),
            DeclaredByteSize = DeclaredByteSize(symbol),
            SourceByteOffset = symbol.Index,
            IsMatrix = symbol.IsMatrix,
        };
    }

    // Half / Short have no 32-bit block representation here — a member declared
    // with one cannot be materialised, so the whole buffer stays flat rather than
    // being given a silently wrong width.
    private static ScalarKind? TryResolveScalarKind(ShaderParamType type) => type switch
    {
        ShaderParamType.Float => ScalarKind.Float,
        ShaderParamType.Int => ScalarKind.Int,
        ShaderParamType.Bool => ScalarKind.UInt,
        ShaderParamType.UInt => ScalarKind.UInt,
        _ => null,
    };

    private static long DeclaredByteSize(NumericShaderParameter symbol)
    {
        long arrayLength = Math.Max(symbol.ArraySize, 1);
        return symbol.IsMatrix
            ? symbol.ColumnCount * 16 * arrayLength
            : arrayLength > 1 ? 16 * arrayLength : symbol.RowCount * symbol.ColumnCount * 4;
    }
}
