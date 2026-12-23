import copy
import unittest

import numpy as np
import scipy.stats as stats

import smt.design_space as ds
from smt.sampling_methods import LHS
from smt.applications.mixed_integer import MixedIntegerSamplingMethod

from smt_optim.benchmarks.registry import available, get_problem, list_problems

REQUIRED_ATTRIBUTES = ["name", "num_dim", "num_obj", "num_cstr", "num_fidelity", "tags"]
NUM_SAMPLE = 3
SET_DIM_VALUES = [2, 3, 5, 10]


def get_objectives(prob):
    """Objectives as a list of length num_obj."""
    return [prob.objective] if prob.num_obj == 1 else list(prob.objective)


def iter_callables(prob):
    """Every objective and constraint callable, at every fidelity level."""
    constraints = prob.constraints if prob.num_cstr > 0 else []
    for funcs in get_objectives(prob) + list(constraints):
        yield from [funcs] if prob.num_fidelity == 1 else funcs


def sample_doe(prob, num_sample=NUM_SAMPLE):
    if prob.bounds is not None:
        sampler = stats.qmc.LatinHypercube(d=prob.num_dim, seed=0)
        doe = sampler.random(num_sample)
        return stats.qmc.scale(doe, prob.bounds[:, 0], prob.bounds[:, 1])

    sampler = MixedIntegerSamplingMethod(
        LHS, prob.design_space, criterion="ese", seed=0
    )
    return sampler(num_sample)


class TestBenchmarkProblems(unittest.TestCase):
    def test_registry_is_consistent(self):
        self.assertGreater(len(available), 0)
        for key, prob in available.items():
            with self.subTest(problem=key):
                self.assertEqual(key, prob.__class__.__name__)

        names = [prob.name for prob in available.values()]
        self.assertEqual(
            len(names), len(set(names)), msg="problem names must be unique"
        )

    def test_attributes_are_implemented(self):
        for key, prob in available.items():
            with self.subTest(problem=key):
                for attr in REQUIRED_ATTRIBUTES:
                    self.assertIsNotNone(
                        getattr(prob, attr),
                        msg=f"{key}: '{attr}' was not implemented",
                    )

                self.assertIsInstance(prob.name, str)
                self.assertIsInstance(prob.num_dim, int, msg=f"{key}: num_dim")
                self.assertGreaterEqual(prob.num_dim, 1)
                self.assertIsInstance(prob.num_obj, int)
                self.assertGreaterEqual(prob.num_obj, 1)
                self.assertIsInstance(prob.num_cstr, int)
                self.assertGreaterEqual(prob.num_cstr, 0)
                self.assertIsInstance(prob.num_fidelity, int)
                self.assertGreaterEqual(prob.num_fidelity, 1)

                self.assertIsInstance(prob.tags, list)
                for tag in prob.tags:
                    self.assertIsInstance(tag, str)

    def test_bounds_or_design_space(self):
        for key, prob in available.items():
            with self.subTest(problem=key):
                if prob.bounds is not None:
                    self.assertIsInstance(prob.bounds, np.ndarray)
                    self.assertEqual(prob.bounds.shape, (prob.num_dim, 2))
                    self.assertTrue(np.all(np.isfinite(prob.bounds)))
                    self.assertTrue(np.all(prob.bounds[:, 0] < prob.bounds[:, 1]))
                else:
                    self.assertIsInstance(prob.design_space, ds.DesignSpace)
                    self.assertEqual(
                        len(prob.design_space.design_variables), prob.num_dim
                    )

    def test_objective_and_constraint_structure(self):
        for key, prob in available.items():
            with self.subTest(problem=key):
                objectives = get_objectives(prob)

                if prob.num_obj > 1:
                    self.assertIsInstance(prob.objective, list)
                self.assertEqual(len(objectives), prob.num_obj)

                if prob.num_cstr > 0:
                    self.assertIsInstance(prob.constraints, list)
                    self.assertEqual(len(prob.constraints), prob.num_cstr)
                    constraints = prob.constraints
                else:
                    self.assertIsNone(prob.constraints)
                    constraints = []

                for funcs in objectives + constraints:
                    if prob.num_fidelity == 1:
                        self.assertTrue(callable(funcs))
                    else:
                        self.assertIsInstance(funcs, list)
                        self.assertEqual(len(funcs), prob.num_fidelity)
                        for func in funcs:
                            self.assertTrue(callable(func))

    def test_tags_match_attributes(self):
        for key, prob in available.items():
            with self.subTest(problem=key):
                if "multi-obj" in prob.tags:
                    self.assertGreater(prob.num_obj, 1)
                if "multi-fidelity" in prob.tags:
                    self.assertGreater(prob.num_fidelity, 1)

    def test_evaluations_are_finite_scalars(self):
        for key, prob in available.items():
            with self.subTest(problem=key):
                self._check_evaluations(prob)

    def _check_evaluations(self, prob):
        objectives = get_objectives(prob)
        constraints = prob.constraints if prob.num_cstr > 0 else []
        doe = sample_doe(prob)

        self.assertEqual(doe.shape, (NUM_SAMPLE, prob.num_dim))

        for x in doe:
            for funcs in objectives + constraints:
                if prob.num_fidelity == 1:
                    funcs = [funcs]

                for lvl, func in enumerate(funcs):
                    val = np.asarray(func(x))
                    self.assertLessEqual(val.ndim, 1, msg=f"fidelity {lvl}")
                    self.assertEqual(val.size, 1, msg=f"fidelity {lvl}")
                    self.assertTrue(
                        np.all(np.isfinite(val)), msg=f"fidelity {lvl}: {val}"
                    )

    def test_wrong_input_dimension_raises(self):
        for key, prob in available.items():
            legacy_1d = "batch" in prob.tags and prob.num_dim == 1
            with self.subTest(problem=key):
                for func in iter_callables(prob):
                    bad_inputs = [
                        np.zeros((2, prob.num_dim + 1)),
                        np.zeros((2, 2, prob.num_dim)),
                    ]
                    if not legacy_1d:
                        bad_inputs += [
                            np.zeros(prob.num_dim + 1),
                            np.zeros(max(prob.num_dim - 1, 0)),
                            np.float64(0.5),
                        ]

                    for bad in bad_inputs:
                        with self.assertRaises(ValueError):
                            func(bad)

    def test_one_dimensional_batch_problems_accept_scalars_and_vectors(self):
        probs = [p for p in available.values() if "batch" in p.tags and p.num_dim == 1]
        self.assertGreater(len(probs), 0)

        for prob in probs:
            with self.subTest(problem=prob.name):
                x = np.linspace(prob.bounds[0, 0], prob.bounds[0, 1], 7)
                for func in iter_callables(prob):
                    expected = np.array([np.asarray(func(xi)).item() for xi in x])
                    np.testing.assert_allclose(np.ravel(func(x)), expected)
                    np.testing.assert_allclose(
                        np.ravel(func(x.reshape(-1, 1))), expected
                    )
                    self.assertEqual(np.asarray(func(x[0])).size, 1)

    def test_2d_input_only_accepted_with_batch_tag(self):
        for key, prob in available.items():
            with self.subTest(problem=key):
                doe = sample_doe(prob, num_sample=4)

                for func in iter_callables(prob):
                    if "batch" not in prob.tags:
                        with self.assertRaises(ValueError):
                            func(doe)
                        continue

                    batch = np.asarray(func(doe))
                    self.assertIn(batch.shape, [(4,), (4, 1)])
                    rows = np.array([np.asarray(func(x)).item() for x in doe])
                    np.testing.assert_allclose(batch.ravel(), rows)

    def test_input_dimension_check_follows_set_dim(self):
        for key, prob in available.items():
            if "n_variable" not in prob.tags:
                continue
            with self.subTest(problem=key):
                prob = copy.deepcopy(prob)
                old_dim = prob.num_dim
                prob.set_dim(old_dim + 2)

                for func in iter_callables(prob):
                    with self.assertRaises(ValueError):
                        func(np.full(old_dim, 0.5))

                self._check_evaluations(prob)

    def test_set_dim_for_n_variable_problems(self):
        n_variable = [p for p in available.values() if "n_variable" in p.tags]
        self.assertGreater(len(n_variable), 0)

        for key in [p.__class__.__name__ for p in n_variable]:
            for dim in SET_DIM_VALUES:
                with self.subTest(problem=key, dim=dim):
                    prob = get_problem(key)
                    prob.set_dim(dim)

                    self.assertEqual(prob.num_dim, dim)
                    self.assertEqual(prob.bounds.shape, (dim, 2))
                    self.assertTrue(np.all(prob.bounds[:, 0] < prob.bounds[:, 1]))

                    self._check_evaluations(prob)

    def test_set_dim_can_be_called_repeatedly(self):
        for prob in available.values():
            if "n_variable" not in prob.tags:
                continue
            with self.subTest(problem=prob.name):
                prob = copy.deepcopy(prob)
                for dim in [5, 2, 3]:
                    prob.set_dim(dim)
                    self.assertEqual(prob.bounds.shape, (dim, 2))

    def test_set_dim_raises_for_fixed_dimension_problems(self):
        for key, prob in available.items():
            if "n_variable" in prob.tags:
                continue
            with self.subTest(problem=key):
                prob = copy.deepcopy(prob)
                with self.assertRaises(Exception):
                    prob.set_dim(3)
                self.assertEqual(prob.num_dim, available[key].num_dim)

    def test_get_problem_returns_independent_instances(self):
        prob1 = get_problem("Alos")
        prob2 = get_problem("Alos")

        self.assertIsNot(prob1, prob2)

        original = prob2.num_dim
        prob1.num_dim = 999

        self.assertEqual(prob2.num_dim, original)

        prob1.tags.append("new_tag")
        self.assertNotIn("new_tag", prob2.tags)
        self.assertNotIn("new_tag", available["Alos"].tags)

    def test_get_problem_unknown_name_warns_and_returns_none(self):
        with self.assertWarns(UserWarning):
            self.assertIsNone(get_problem("ThisProblemDoesNotExist"))

    def test_list_problems_returns_independent_instances(self):
        probs1 = list_problems()
        probs2 = list_problems()

        self.assertIsNot(probs1, probs2)
        for p1, p2 in zip(probs1, probs2):
            self.assertIsNot(p1, p2)
            self.assertIsNot(p1, available[p1.__class__.__name__])

    def test_list_problems_without_filters_returns_everything(self):
        probs = list_problems(num_obj=None)
        self.assertEqual(len(probs), len(available))

    def test_list_problems_range_filters(self):
        cases = {
            "num_dim": [2, 3],
            "num_obj": [2, 2],
            "num_cstr": [1, 2],
            "num_fidelity": [2, 3],
        }
        for attr, (low, high) in cases.items():
            with self.subTest(filter=attr):
                kwargs = {"num_obj": None, attr: [low, high]}
                probs = list_problems(**kwargs)
                self.assertGreater(len(probs), 0)
                for prob in probs:
                    self.assertTrue(low <= getattr(prob, attr) <= high)

                expected = sum(
                    low <= getattr(p, attr) <= high for p in available.values()
                )
                self.assertEqual(len(probs), expected)

    def test_list_problems_tag_filter(self):
        probs = list_problems(num_obj=None, tags=["sfu"])
        self.assertGreater(len(probs), 0)
        for prob in probs:
            self.assertIn("sfu", prob.tags)

        probs = list_problems(num_obj=None, tags=["sfu", "n_variable"])
        for prob in probs:
            self.assertTrue({"sfu", "n_variable"}.issubset(prob.tags))

        self.assertEqual(list_problems(num_obj=None, tags=["no_such_tag"]), [])


if __name__ == "__main__":
    unittest.main()
