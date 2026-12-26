using Xunit;
using static Ruri.ShaderTools.Unity.ShaderLab.VariantEquivalenceAnalyzer;

namespace Ruri.ShaderTools.Tests;

public sealed class VariantBindingPlannerTests
{
    [Theory]
    [InlineData(256, 64, 4)]      // Baseline 32. The doubling limit binds before +128.
    [InlineData(2048, 256, 8)]    // Baseline 128. Both limits coincide.
    [InlineData(4096, 256, 16)]   // Baseline 256. Doubling would exceed +128.
    public void ExpensiveFragmentsCannotExceedVertexBudget(int vertices, int expectedVertex, int expectedFragment)
    {
        int[] states = [2, 2, 2, 2];
        var keep = ChooseVertexBindings(vertices, 16, states, double.MaxValue);
        Assert.NotNull(keep);
        Assert.Equal((expectedVertex, expectedFragment), Project(vertices, 16, states, keep));
    }

    [Fact]
    public void LargeExclusiveDimensionCannotBeSplitToFitTheBudget()
    {
        var keep = ChooseVertexBindings(130, 13, [13], 1000);
        Assert.NotNull(keep);
        Assert.False(Assert.Single(keep));
    }

    [Fact]
    public void LargePassBudgetUsesActualLegacyGreedyPlan()
    {
        // The unconstrained optimum prefers 1024 VS at equal cost. The previous
        // greedy allocation had 768 VS, so the new plan must stay within 896.
        int[] states = [.. Enumerable.Repeat(2, 12), 3];
        var keep = ChooseVertexBindings(24576, 98304, states, 100);
        Assert.NotNull(keep);
        Assert.Equal((768, 256), Project(24576, 98304, states, keep));
    }

    [Fact]
    public void ThirtyTogglesHaveOnlyThirtyOneReachableProducts()
    {
        const int count = 1 << 30;
        int[] states = [.. Enumerable.Repeat(2, 30)];
        var keep = ChooseVertexBindings(count, count, states, 1000);
        Assert.NotNull(keep);
        Assert.Equal((65536, 16384), Project(count, count, states, keep));
        Assert.Equal(Enumerable.Range(0, 30).Select(i => i < 16), keep);
        Assert.Equal(keep, ChooseVertexBindings(count, count, states, 1000));
    }

    [Fact]
    public void InvalidOrOverflowingProductsCannotProducePartialAssignments()
    {
        Assert.Null(ChooseVertexBindings(8, 9, [2, 2]));
        Assert.Null(ChooseVertexBindings(9, 8, [2, 2]));
        Assert.Null(ChooseVertexBindings(8, 8, [1]));
        Assert.Null(ChooseVertexBindings(8, 8, [0]));
        Assert.Null(ChooseVertexBindings(int.MaxValue, int.MaxValue, [.. Enumerable.Repeat(2, 31)]));
        Assert.Null(ChooseVertexBindings(int.MaxValue, int.MaxValue, [int.MaxValue, int.MaxValue]));
    }

    [Fact]
    public void ProductSearchMatchesExhaustiveMasksIncludingEqualProductsAndCosts()
    {
        int[][] cases = [[], [2], [2, 3, 6], [6, 3, 2], [3, 3, 2, 2], [2, 4, 3, 2, 5, 2], [13, 2, 2, 4]];
        foreach (var states in cases)
        foreach (var (v, f) in new[] { (1, 1), (8, 1), (1, 3), (5, 2) })
        {
            int total = states.Aggregate(1, (a, b) => a * b);
            int vertices = total * v, fragments = total * f;
            var plans = Enumerable.Range(0, 1 << states.Length).Select(mask =>
            {
                var keep = Enumerable.Range(0, states.Length).Select(i => (mask & (1 << i)) != 0).ToArray();
                var (vs, ps) = Project(vertices, fragments, states, keep);
                return (vs, ps, mask, keep);
            }).ToArray();
            int baseline = plans.MinBy(p => (p.vs + 4 * p.ps, p.ps, p.mask)).vs;
            foreach (double weight in new[] { 0.25, 1, 4, 5.5, 8, 28, 1000 })
            {
                var best = plans.Where(p => p.vs <= baseline * 2 && p.vs <= baseline + 128)
                    .MinBy(p => (p.vs + weight * p.ps, p.ps, p.mask));
                Assert.Equal(best.keep, ChooseVertexBindings(vertices, fragments, states, weight));
            }
        }
    }

    [Fact]
    public void GeometryProductsMatchBruteForceIncludingTiesAndVertexBudget()
    {
        int[][] cases = [[], [2], [2, 3, 6], [6, 3, 2], [2, 4, 3, 2, 5, 2], [13, 2, 2, 4]];
        foreach (int[] states in cases)
        foreach (var (v, g, f) in new[] { (1, 1, 1), (8, 1, 1), (1, 3, 4), (30, 2, 2) })
        {
            int total = states.Aggregate(1, (a, b) => a * b);
            var plans = Enumerable.Range(0, (int)Math.Pow(3, states.Length)).Select(code =>
            {
                int vs = v, gs = g, ps = f, digits = code;
                var bindings = new int[states.Length];
                for (int i = 0; i < states.Length; i++, digits /= 3)
                {
                    switch (digits % 3)
                    {
                        case 0: ps *= states[i]; bindings[i] = Fragment; break;
                        case 1: gs *= states[i]; bindings[i] = Geometry; break;
                        case 2: vs *= states[i]; bindings[i] = Vertex; break;
                    }
                }
                return (vs, gs, ps, code, bindings);
            }).ToArray();
            int baseline = plans.MinBy(p => (p.vs + 4 * (p.gs + p.ps), p.ps, p.gs, p.code)).vs;
            foreach (var (vc, gc, fc) in new[] { (1d, 1d, 1d), (1, 4, 4), (5, .25, 11), (1, 500, 2000) })
            {
                var best = plans.Where(p => p.vs <= baseline * 2 && p.vs <= baseline + 128)
                    .MinBy(p => (p.vs * vc + p.gs * gc + p.ps * fc, p.ps, p.gs, p.code));
                Assert.Equal(best.bindings, ChooseGeometryBindings(v * total, g * total, f * total, states, vc, gc, fc));
            }
        }
    }

    [Fact]
    public void GeometryPlannerRejectsInvalidProductsAndScalesToThirtyDimensions()
    {
        Assert.Null(ChooseGeometryBindings(8, 9, 8, [2, 2], 1, 1, 1));
        Assert.Null(ChooseGeometryBindings(8, 8, 8, [0], 1, 1, 1));
        Assert.Null(ChooseGeometryBindings(8, 8, 8, [1], 1, 1, 1));
        Assert.Null(ChooseGeometryBindings(int.MaxValue, int.MaxValue, int.MaxValue,
            [.. Enumerable.Repeat(2, 31)], 1, 1, 1));
        const int n = 1 << 30;
        int[] states = [.. Enumerable.Repeat(2, 30)];
        var expected = Enumerable.Repeat(Vertex, 10).Concat(Enumerable.Repeat(Geometry, 10))
            .Concat(Enumerable.Repeat(Fragment, 10)).ToArray();
        Assert.Equal(expected, ChooseGeometryBindings(n, n, n, states, 1, 1, 1));
        Assert.Equal(expected, ChooseGeometryBindings(n, n, n, states, double.MaxValue, double.MaxValue, double.MaxValue));
    }

    private static (int Vertex, int Fragment) Project(int vs, int ps, int[] states, bool[] keep)
    {
        for (int i = 0; i < states.Length; i++)
        {
            if (keep[i]) ps /= states[i];
            else vs /= states[i];
        }
        return (vs, ps);
    }
}
