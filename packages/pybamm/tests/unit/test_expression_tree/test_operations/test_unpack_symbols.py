#
# Tests for the symbol unpacker
#
import pybamm


class TestSymbolUnpacker:
    def test_basic_symbols(self):
        a = pybamm.Scalar(1)
        unpacker = pybamm.SymbolUnpacker(pybamm.Scalar)

        unpacked = unpacker.unpack_symbol(a)
        assert unpacked == {a}

        b = pybamm.Parameter("b")
        unpacker_param = pybamm.SymbolUnpacker(pybamm.Parameter)

        unpacked = unpacker_param.unpack_symbol(a)
        assert unpacked == set()

        unpacked = unpacker_param.unpack_symbol(b)
        assert unpacked == {b}

    def test_binary(self):
        a = pybamm.Scalar(1)
        b = pybamm.Parameter("b")

        unpacker = pybamm.SymbolUnpacker(pybamm.Scalar)
        unpacked = unpacker.unpack_symbol(a + b)
        assert unpacked == {a}

        unpacker_param = pybamm.SymbolUnpacker(pybamm.Parameter)
        unpacked = unpacker_param.unpack_symbol(a + b)
        assert unpacked == {b}

    def test_unpack_variable_metadata(self):
        scale = pybamm.Parameter("scale")
        reference = pybamm.Parameter("reference")
        lower_bound = pybamm.Parameter("lower bound")
        upper_bound = pybamm.Parameter("upper bound")
        variable = pybamm.Variable(
            "variable",
            scale=scale,
            reference=reference,
            bounds=(lower_bound, upper_bound),
        )

        unpacked = pybamm.SymbolUnpacker(pybamm.Parameter).unpack_symbol(variable)

        assert unpacked == {scale, reference, lower_bound, upper_bound}

    def test_unpack_list_of_symbols(self):
        a = pybamm.Scalar(1)
        b = pybamm.Parameter("b")
        c = pybamm.Parameter("c")

        unpacker = pybamm.SymbolUnpacker(pybamm.Parameter)
        unpacked = unpacker.unpack_list_of_symbols([a + b, a - c, b + c])
        assert unpacked == {b, c}

    def test_unpack_list_of_symbols_sharing_subtrees(self):
        # Running sums share every earlier sum, as a fitted table's values can
        inputs = [pybamm.InputParameter(f"p{i}") for i in range(4)]
        sums = [inputs[0]]
        for parameter in inputs[1:]:
            sums.append(sums[-1] + parameter)
        copy = sums[2].create_copy()

        unpacker = pybamm.SymbolUnpacker(pybamm.InputParameter)
        unpacked = unpacker.unpack_list_of_symbols([*sums, copy, sums[1] * 2])
        assert unpacked == set(inputs)

    def test_unpack_list_of_symbols_deeper_than_the_recursion_limit(self):
        total = pybamm.InputParameter("p0")
        for i in range(1, 3000):
            total = total + pybamm.InputParameter(f"p{i}")

        unpacker = pybamm.SymbolUnpacker(pybamm.InputParameter)
        assert len(unpacker.unpack_list_of_symbols([total])) == 3000

    def test_unpack_list_of_symbols_reuses_unpacked_symbols(self):
        a, b, cached = (pybamm.Parameter(name) for name in ("a", "b", "cached"))
        unpacker = pybamm.SymbolUnpacker(
            pybamm.Parameter, unpacked_symbols={a + b: {cached}}
        )
        assert unpacker.unpack_list_of_symbols([(a + b) * 2]) == {cached}

    def test_unpack_parameter_values(self):
        a = pybamm.Scalar(1)
        b = pybamm.Parameter("b")
        c = pybamm.Parameter("c")

        param_vals = {"x": a + b, "y": 0.5, "z": a - c}
        unpacker = pybamm.SymbolUnpacker(pybamm.Parameter)
        unpacked = unpacker.unpack_parameter_values(param_vals)
        assert unpacked == {b, c}
