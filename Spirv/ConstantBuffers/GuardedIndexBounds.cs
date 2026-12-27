using Ruri.ShaderTools.Spirv.Analysis;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// Upper bounds for loop indices at a particular access. A loop may step by
/// several registers per iteration, so a declaration alone cannot bound it.
/// Walk backwards over all incoming edges, pairing each phi with the value
/// from that edge. Unknown paths invalidate the proof.
/// </summary>
internal sealed class GuardedIndexBounds
{
    private const int MaxQueries = 4096;
    private readonly record struct Edge(uint From, uint Condition, bool Taken);
    private readonly record struct Test(uint Id, bool Nonzero);
    private readonly record struct Query(uint Block, uint Value, Test When = default);
    private readonly Dictionary<uint, List<Edge>> _incoming = [];
    private readonly Dictionary<uint, uint> _blocks = [];
    private readonly Dictionary<(uint Block, uint Value), uint?> _cache = [];
    private readonly GlslStd450 _glsl = new();
    private readonly ResultIdTable _definitions;
    private readonly ConstantValueMap _constants;

    public GuardedIndexBounds(StructuringContext context)
    {
        _definitions = context.Definitions;
        _constants = context.Constants;
        uint block = 0;
        foreach (var op in context.Module.Instructions)
        {
            switch (op.OpCode)
            {
                case OpExtInstImport: _glsl.Import(op.Words); break;
                case OpLabel when op.WordCount < 2:
                case OpBranch when op.WordCount < 2:
                case OpBranchConditional when op.WordCount < 4:
                    _blocks.Clear();
                    return;
                case OpLabel: block = op[1]; break;
                case OpBranch: Add(op[1], new Edge(block, 0, false)); break;
                case OpBranchConditional:
                    Add(op[2], new Edge(block, op[1], true));
                    Add(op[3], new Edge(block, op[1], false));
                    break;
                case OpSwitch:
                    // Case literals have variable width. Never omit a possible predecessor.
                    _blocks.Clear();
                    return;
                case OpAccessChain or OpInBoundsAccessChain or OpPhi or OpSelect or OpISub or OpExtInst:
                    if (op.WordCount >= 3) _blocks[op[2]] = block;
                    break;
            }
        }

        void Add(uint target, Edge edge)
        {
            if (!_incoming.TryGetValue(target, out var edges)) _incoming[target] = edges = [];
            edges.Add(edge);
        }
    }

    public uint? Maximum(uint chain, uint value)
    {
        if (!_blocks.TryGetValue(chain, out uint block) || !IsInt32(value)) return null;
        if (!_cache.TryGetValue((block, value), out uint? result))
            _cache[(block, value)] = result = Trace(new Query(block, value));
        return result;
    }

    private bool IsInt32(uint id)
        => _definitions.TryGetDefinition(id, out var value) && value.WordCount >= 3
            && SlotExpressionDecomposer.IsInt32(_definitions, value[1]);

    private uint? Trace(Query start)
    {
        uint? maximum = null;
        var pending = new Stack<Query>();
        var seen = new HashSet<Query>();
        pending.Push(start);
        while (pending.TryPop(out var query))
        {
            if (!seen.Add(query)) continue;
            if (seen.Count > MaxQueries) return null;
            var (block, value, when) = query;
            if (when.Id != 0 && KnownTruth(when.Id) is bool truth)
            {
                if (truth != when.Nonzero) continue;
                when = default;
            }
            if (_constants.TryGetValue(value, out uint literal))
            {
                maximum = Math.Max(maximum ?? 0, literal);
                continue;
            }
            if (!_definitions.TryGetDefinition(value, out var op)) return null;
            if (_blocks.GetValueOrDefault(value) == block && op.OpCode == OpSelect && op.WordCount == 6)
            {
                // Track the selector alongside the index through parallel phis.
                // An inactive arm may carry a sentinel such as UINT_MAX.
                pending.Push(new Query(block, op[4], Normalize(op[3], true)));
                pending.Push(new Query(block, op[5], Normalize(op[3], false)));
                continue;
            }
            if (op.OpCode == OpISub && op.WordCount == 5 && _constants.TryGetValue(op[4], out uint n) && n == 1
                && UpperLimit(op[3]) is uint count && count > 0 && NonzeroOnEntry(block, op[3]))
            {
                maximum = Math.Max(maximum ?? 0, count - 1);
                continue;
            }
            if (op.OpCode is not (OpPhi or OpSelect) || !_incoming.TryGetValue(block, out var edges)) return null;
            foreach (var edge in edges)
            {
                uint index = Incoming(value, block, edge.From);
                Test condition = when with { Id = Incoming(when.Id, block, edge.From) };
                if (index == 0 || when.Id != 0 && condition.Id == 0) return null;
                if (condition.Id == 0 && edge.Condition != 0)
                {
                    var test = Normalize(edge.Condition, edge.Taken);
                    if (_definitions.DefinitionOf(test.Id)?.OpCode == OpPhi) condition = test;
                }
                // The false edge of (limit <= i) proves i < limit within the loop body.
                if (!edge.Taken && _definitions.TryGetDefinition(edge.Condition, out var compare)
                    && compare.OpCode == (ushort)SpvOperandLayoutOpcode.OpULessThanEqual && compare.WordCount == 5
                    && compare[4] == index && UpperLimit(compare[3]) is uint limit && limit > 0)
                {
                    maximum = Math.Max(maximum ?? 0, limit - 1);
                    continue;
                }
                pending.Push(new Query(edge.From, index, condition));
            }
        }
        return maximum;
    }

    private uint Incoming(uint id, uint block, uint from)
    {
        if (id == 0 || _blocks.GetValueOrDefault(id) != block
            || !_definitions.TryGetDefinition(id, out var op) || op.OpCode != OpPhi) return id;
        for (int i = 3; i + 1 < op.WordCount; i += 2)
            if (op[i + 1] == from) return op[i];
        return 0;
    }

    private uint? UpperLimit(uint id)
    {
        if (_constants.TryGetValue(id, out uint literal)) return literal;
        const uint UMin = 38;
        if (_definitions.TryGetDefinition(id, out var op) && op.OpCode == OpExtInst && op.WordCount == 7
            && _glsl.Instruction(op.Words) == UMin && _constants.TryGetValue(op[6], out uint bound)) return bound;
        return null;
    }

    private bool NonzeroOnEntry(uint block, uint value)
    {
        var pending = new Stack<uint>();
        var seen = new HashSet<uint>();
        pending.Push(block);
        while (pending.TryPop(out uint current))
        {
            if (!seen.Add(current)) continue;
            if (current == _blocks.GetValueOrDefault(value) || !_incoming.TryGetValue(current, out var edges)) return false;
            foreach (var edge in edges)
                if (Normalize(edge.Condition, edge.Taken) != new Test(value, true)) pending.Push(edge.From);
        }
        return true;
    }

    private Test Normalize(uint id, bool taken)
    {
        if (_definitions.TryGetDefinition(id, out var negation)
            && negation.OpCode == (ushort)SpvOperandLayoutOpcode.OpLogicalNot && negation.WordCount == 4)
        {
            id = negation[3];
            taken = !taken;
        }
        if (_definitions.TryGetDefinition(id, out var compare) && compare.WordCount == 5
            && IsInt32(compare[4]) && _constants.TryGetValue(compare[4], out uint zero) && zero == 0)
        {
            if (compare.OpCode == (ushort)SpvOperandLayoutOpcode.OpINotEqual) return new Test(compare[3], taken);
            if (compare.OpCode == (ushort)SpvOperandLayoutOpcode.OpIEqual) return new Test(compare[3], !taken);
        }
        return new Test(id, taken);
    }

    private bool? KnownTruth(uint id) => _definitions.DefinitionOf(id)?.OpCode switch
    {
        OpConstantTrue => true,
        OpConstantFalse => false,
        _ => IsInt32(id) && _constants.TryGetValue(id, out uint value) ? value != 0 : null,
    };
}
