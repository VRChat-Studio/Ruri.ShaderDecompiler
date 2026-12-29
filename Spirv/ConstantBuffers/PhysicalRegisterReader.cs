using static Ruri.ShaderTools.Spirv.SpvOpCode;
using Op = Silk.NET.SPIRV.Op;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// Read a physical register from a partition of vectors or a dense struct array.
/// A byte address wraps modulo 2^28 registers. For e.g. seven registers per
/// instance this can change the field as well as the instance. Divide the
/// original register only after the wrap and guard both arrays before loading.
/// </summary>
internal static class PhysicalRegisterReader
{
    public static int ReplaceLoad(SpirvModule module, int index, RetargetedChain chain, SpirvInstruction load)
    {
        var path = chain.OriginalAccessPath;
        uint result = path.ComponentId == 0 ? load[2] : module.AllocateId();
        Span<uint> call = stackalloc uint[]
        {
            MakeInstructionWord(OpFunctionCall, 5), chain.Plan.Block.ElementTypeId, result,
            chain.Plan.RegisterReaderId, path.RegisterId,
        };
        if (path.ComponentId == 0)
        {
            load.SetWords(call);
            return 0;
        }

        module.Instructions.Insert(index, module.CreateInstruction(OpFunctionCall, call));
        load.SetWords([MakeInstructionWord(OpVectorExtractDynamic, 5), load[1], load[2], result, path.ComponentId]);
        return 1;
    }

    public static void Emit(StructuringContext context, BlockRewritePlan plan)
    {
        var module = context.Module;
        var body = plan.Layout.Members[0];
        uint vector = plan.Block.ElementTypeId, scalar = context.Types.FloatTypeId;
        uint number = context.Types.UIntTypeId;
        uint boolean = Type(OpTypeBool);
        uint signature = Type((ushort)Op.TypeFunction, vector, number);
        uint zero = module.AllocateId();
        module.AppendType(Instruction(OpConstantNull, vector, zero));
        module.InsertDebugName(plan.RegisterReaderId, "ReadRegister_" + plan.Name);

        var code = new List<SpirvInstruction>();
        uint register = module.AllocateId();
        EmitOp(OpFunction, vector, plan.RegisterReaderId, 0, signature);
        EmitOp(OpFunctionParameter, number, register);
        EmitOp(OpLabel, module.AllocateId());

        if (body.Shape.Kind == MemberShapeKind.Vector)
        {
            // Compare the original wrapped register before subtracting a base.
            // Each returning arm loads only its own member.
            for (int i = 0; i < plan.Layout.Members.Count; i++)
            {
                var region = plan.Layout.Members[i];
                uint next = module.AllocateId(), hit = module.AllocateId();
                uint start = (uint)region.RegisterOffset;
                uint endRegister = start + (uint)region.RegisterCount;
                uint condition = Binary((ushort)Op.ULessThan, boolean, register, Constant(endRegister));
                EmitOp((ushort)Op.SelectionMerge, next, 0);
                EmitOp(OpBranchConditional, condition, hit, next);
                EmitOp(OpLabel, hit);
                uint index = Constant((uint)i);
                uint value = region.RegisterCount == 1 ? Read(vector, index)
                    : Read(vector, index, start == 0 ? register : Binary(OpISub, number, register, Constant(start)));
                EmitOp(OpReturnValue, value);
                EmitOp(OpLabel, next);
            }
            EmitOp(OpReturnValue, zero);
            EmitOp(OpFunctionEnd);
            module.Instructions.AddRange(code);
            return;
        }

        // Early returns keep speculative reads out of the other region.
        uint withinBuffer = module.AllocateId(), outside = module.AllocateId();
        BranchBelow((uint)plan.Block.ArrayLength, withinBuffer, outside);
        EmitOp(OpLabel, outside);
        EmitOp(OpReturnValue, zero);
        EmitOp(OpLabel, withinBuffer);

        bool hasTail = plan.Layout.Members.Count == 2;
        if (hasTail)
        {
            uint withinStruct = module.AllocateId(), tail = module.AllocateId();
            BranchBelow((uint)body.RegisterCount, withinStruct, tail);
            EmitOp(OpLabel, tail);
            uint tailValue;
            if (plan.Layout.Members[1].Shape.ArrayLength == 1)
            {
                tailValue = Read(vector, Constant(1));
            }
            else
            {
                uint offset = Binary(OpISub, number, register, Constant((uint)body.RegisterCount));
                tailValue = Read(vector, Constant(1), offset);
            }
            EmitOp(OpReturnValue, tailValue);
            EmitOp(OpLabel, withinStruct);
        }

        uint stride = (uint)body.Shape.StructElementStride / 16;
        uint instance = Binary((ushort)Op.UDiv, number, register, Constant(stride));
        uint field = Binary((ushort)Op.UMod, number, register, Constant(stride));
        uint end = module.AllocateId();
        // Struct indices must be constants. One switch covers every register
        // in an element, including each physical column of a matrix.
        uint[] cases = new uint[2 + 2 * stride];
        cases[0] = field;
        cases[1] = end;
        for (uint i = 0; i < stride; i++)
        {
            cases[2 + 2 * i] = i;
            cases[3 + 2 * i] = module.AllocateId();
        }
        EmitOp((ushort)Op.SelectionMerge, end, 0);
        EmitOp(OpSwitch, cases);
        uint member = 0;
        foreach (var child in body.Shape.StructMembers!)
        {
            uint childIndex = Constant(member++);
            for (uint column = 0; column < child.Shape.Columns; column++)
            {
                EmitOp(OpLabel, cases[3 + 2 * (child.RegisterOffset + column)]);
                if (child.Shape.Kind == MemberShapeKind.Vector)
                {
                    EmitOp(OpReturnValue, Read(vector, Constant(0), instance, childIndex));
                    continue;
                }

                // Same transpose as AccessTranslator.ResolveMember: physical
                // column c, lane r is logical SPIR-V [r][c].
                uint[] lanes = new uint[4];
                for (uint row = 0; row < lanes.Length; row++)
                    lanes[row] = Read(scalar, Constant(0), instance, childIndex, Constant(row), Constant(column));
                uint gathered = module.AllocateId();
                EmitOp(OpCompositeConstruct, [vector, gathered, .. lanes]);
                EmitOp(OpReturnValue, gathered);
            }
        }
        EmitOp(OpLabel, end);
        EmitOp(OpReturnValue, zero);
        EmitOp(OpFunctionEnd);
        module.Instructions.AddRange(code);

        uint Constant(uint value) => context.Types.InternUIntConstant(value);

        SpirvInstruction Instruction(ushort opcode, params ReadOnlySpan<uint> operands)
            => module.CreateInstruction(opcode, [MakeInstructionWord(opcode, (ushort)(1 + operands.Length)), .. operands]);

        void EmitOp(ushort opcode, params ReadOnlySpan<uint> operands) => code.Add(Instruction(opcode, operands));

        uint Type(ushort opcode, params uint[] operands)
        {
            foreach (var op in module.Instructions)
                if (op.OpCode == opcode && op.Words[2..].SequenceEqual(operands)) return op[1];
            uint id = module.AllocateId();
            module.AppendType(Instruction(opcode, [id, .. operands]));
            return id;
        }

        uint Binary(ushort opcode, uint type, uint left, uint right)
        {
            uint id = module.AllocateId();
            EmitOp(opcode, type, id, left, right);
            return id;
        }

        void BranchBelow(uint bound, uint merge, uint otherwise)
        {
            uint condition = Binary((ushort)Op.ULessThan, boolean, register, Constant(bound));
            EmitOp((ushort)Op.SelectionMerge, merge, 0);
            EmitOp(OpBranchConditional, condition, merge, otherwise);
        }

        uint Read(uint type, params ReadOnlySpan<uint> indices)
        {
            uint pointer = module.AllocateId(), id = module.AllocateId();
            EmitOp(OpAccessChain, [context.UniformPointerTypes[type], pointer, plan.Block.VariableId, .. indices]);
            EmitOp(OpLoad, type, id, pointer);
            return id;
        }
    }
}
