using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// Resolve a flat register and lane to a member path in literal values first.
/// Layout validation and constant collection run before all type and constant
/// ids exist. Only Translate binds the path to ids for emission.
/// </summary>
internal static class AccessTranslator
{
    internal readonly record struct ElementIndex(int Multiplier, int Addend, uint? Mask);

    // Dynamic array indices always follow the top-level member at position 1.
    // The static suffix may itself contain a struct child and an array index.
    internal sealed class Location
    {
        public List<uint> Indices { get; } = new();
        public ElementIndex? Dynamic { get; set; }
        public uint? MatrixColumn { get; set; }
        public uint TypeId { get; set; }
        public BlockMemberLayout Member { get; set; } = null!;
    }

    public static AccessTranslation? Translate(BlockLayout layout, FlatAccessPath path, ConstantValueMap constants)
    {
        Location? location = Resolve(layout, path);
        if (location is null || location.TypeId == 0) return null;

        var indices = location.Indices;
        for (int i = 0; i < indices.Count; i++)
        {
            if (!constants.TryGetId(indices[i], out uint id)) return null;
            indices[i] = id;
        }

        DerivedIndex? derived = null;
        if (location.Dynamic is { } element)
        {
            uint indexId = path.Slot.DynamicIndexId;
            if (element.Mask.HasValue || element.Multiplier != 1 || element.Addend != 0)
            {
                uint maskId = 0;
                if (element.Mask is uint mask && !constants.TryGetId(mask, out maskId)
                    || !constants.TryGetId((uint)element.Multiplier, out uint multiplierId)
                    || !constants.TryGetId((uint)element.Addend, out uint addendId)) return null;
                derived = new DerivedIndex(1, indexId, maskId, element.Multiplier, multiplierId, element.Addend, addendId,
                    MaskResult: path.Slot.RegisterModulus.HasValue);
            }
            indices.Insert(1, indexId);
        }

        MatrixColumnRead? gather = null;
        if (location.MatrixColumn is uint column)
        {
            if (!constants.TryGetId(column, out uint columnId)) return null;
            gather = new MatrixColumnRead(location.Member.ScalarTypeId, location.Member.Shape.Rows, columnId);
        }
        return new AccessTranslation { Indices = indices, MemberTypeId = location.TypeId, Derived = derived, MatrixColumn = gather };
    }

    public static Location? Resolve(BlockLayout layout, FlatAccessPath path, bool validateExtent = false)
    {
        SlotExpression slot = path.Slot;
        int register = slot.ConstantRegisterOffset;
        int? component = path.ExtraIndices.Count == 0 ? null : path.ExtraIndices[0];
        if (path.ExtraIndices.Count > 1 || component is < 0 or > 3
            || register < 0 || register >= layout.RequiredRegisterCount
            || !slot.IsStatic && slot.DynamicIndexStride <= 0
            || slot.IndexMaximum is uint limit
                && register + (long)limit * slot.DynamicIndexStride >= layout.RequiredRegisterCount) return null;

        for (int i = 0; i < layout.Members.Count; i++)
        {
            BlockMemberLayout member = layout.Members[i];
            int local = register - member.RegisterOffset;
            if (local < 0 || local >= member.RegisterCount) continue;

            ElementIndex? dynamic = null;
            if (!slot.IsStatic)
            {
                if (!TryElementIndex(slot, member, local, layout.RequiredRegisterCount, validateExtent, out var element)) continue;
                dynamic = element;
                local %= ElementStride(member.Shape);
            }

            var location = new Location { Dynamic = dynamic };
            location.Indices.Add((uint)i);
            if (ResolveMember(location, member, local, component, dynamic.HasValue)) return location;
        }
        return null;
    }

    private static int ElementStride(MemberShape shape) => shape.Kind switch
    {
        MemberShapeKind.Matrix => shape.Columns,
        MemberShapeKind.Struct => (int)(shape.StructElementStride / 16),
        _ => 1,
    };

    private static bool TryElementIndex(SlotExpression slot, BlockMemberLayout member, int local, int registers,
        bool validateExtent, out ElementIndex element)
    {
        element = default;
        MemberShape shape = member.Shape;
        int stride = ElementStride(shape);
        if (shape.ArrayLength <= 1 || stride <= 0 || slot.DynamicIndexStride % stride != 0) return false;

        int multiplier = slot.DynamicIndexStride / stride;
        int addend = local / stride;
        if (slot.IndexMaximum is uint maximum)
        {
            // An existing AND may address a flexible instance array beyond its
            // minimum declaration. Never use that exception to shorten storage
            // or to introduce a new masked read when recovering a BFI.
            bool requireBound = shape.Kind != MemberShapeKind.Struct || slot.IndexMask.HasValue;
            if ((requireBound || validateExtent) && (long)maximum * multiplier + addend >= shape.ArrayLength)
                return false;
        }
        else if (validateExtent && (slot.IsOpaque || member.IsSynthesized || shape.Kind == MemberShapeKind.Struct
            || multiplier != 1 || addend != 0))
        {
            // Only an exact element index can inherit a finite declared array
            // bound. Each chain must establish this independently.
            return false;
        }
        uint? mask = slot.IndexMask;
        if (slot.RegisterModulus is uint modulus)
        {
            // A wrap must preserve the column within the element. If S divides
            // the register period M, the member-relative element for an in-array
            // read is (multiplier*x + addend) mod (M/S).
            if (member.IsSynthesized || shape.Kind == MemberShapeKind.Struct || modulus % stride != 0)
                return false;

            // Only a unit index inherits the authored array contract. For other
            // steps, every reachable in-buffer register must belong to this array.
            // gcd(dynamic stride, M) is its lowest set bit since M is a power of two.
            if (multiplier != 1 || addend != 0)
            {
                int step = slot.DynamicIndexStride & -slot.DynamicIndexStride;
                int first = slot.ConstantRegisterOffset % step;
                int last = first + (registers - 1 - first) / step * step;
                if (first < member.RegisterOffset || last >= member.RegisterOffset + member.RegisterCount)
                    return false;
            }
            mask = modulus / (uint)stride - 1;
        }
        element = new ElementIndex(multiplier, addend, mask);
        return true;
    }

    private static bool ResolveMember(Location location, BlockMemberLayout member, int local, int? component, bool indexed)
    {
        MemberShape shape = member.Shape;
        int stride = ElementStride(shape);
        if (stride <= 0 || local < 0 || local / stride >= shape.ArrayLength) return false;
        if (!indexed && shape.ArrayLength > 1) location.Indices.Add((uint)(local / stride));
        int register = local % stride;

        if (shape.Kind == MemberShapeKind.Struct)
        {
            if (shape.StructMembers is not { } children) return false;
            long offset = register * 16L + component.GetValueOrDefault() * 4L;
            for (int i = 0; i < children.Count; i++)
            {
                BlockMemberLayout child = children[i];
                if (offset < child.ByteOffset || offset >= child.ByteOffset + child.SpanBytes) continue;
                location.Indices.Add((uint)i);
                return ResolveMember(location, child, register - child.RegisterOffset, component, false);
            }
            return false;
        }

        location.Member = member;
        if (shape.Kind == MemberShapeKind.Matrix)
        {
            // Register c, lane r is HLSL M[r][c]. The transposed SPIR-V
            // matrix stores it at logical column r, component c.
            if (component is int row)
            {
                if (row >= shape.Rows) return false;
                location.Indices.Add((uint)row);
                location.Indices.Add((uint)register);
                location.TypeId = member.ScalarTypeId;
            }
            else
            {
                location.MatrixColumn = (uint)register;
                location.TypeId = member.ColumnVectorTypeId;
            }
            return true;
        }

        int lane = component.GetValueOrDefault() - member.ByteOffset % 16 / 4;
        if (lane < 0 || lane >= shape.Rows) return false;
        if (component.HasValue && shape.Kind == MemberShapeKind.Vector)
        {
            location.Indices.Add((uint)lane);
            location.TypeId = member.ScalarTypeId;
        }
        else
        {
            location.TypeId = shape.ArrayLength > 1 ? member.ArrayElementTypeId : member.ResolvedTypeId;
        }
        return true;
    }
}
