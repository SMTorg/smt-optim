import unittest

from smt_optim.acquisition_strategies import SEGO


class TestMFSEGODeprecation(unittest.TestCase):
    def test_package_alias_warns(self):
        import smt_optim.acquisition_strategies as pkg

        with self.assertWarns(DeprecationWarning):
            cls = pkg.MFSEGO
        self.assertIs(cls, SEGO)

    def test_module_alias_warns(self):
        from smt_optim.acquisition_strategies import mfsego

        with self.assertWarns(DeprecationWarning):
            cls = mfsego.MFSEGO
        self.assertIs(cls, SEGO)

        with self.assertWarns(DeprecationWarning):
            mfsego.build_scipy_constraints

    def test_unknown_attribute(self):
        from smt_optim.acquisition_strategies import mfsego

        with self.assertRaises(AttributeError):
            mfsego.does_not_exist


if __name__ == "__main__":
    unittest.main()
