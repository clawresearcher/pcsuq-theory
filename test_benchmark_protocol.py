"""Acceptance tests for the generic aligned protocol/metric gate (G04)."""

from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_array_equal
from sklearn.linear_model import LinearRegression

from benchmark_protocol import (
    ALIGNED_AGGREGATION_POLICY_ID,
    ALIGNED_RNG_POLICY_ID,
    EXACT_RANK_POLICY_ID,
    METRIC_POLICY_ID,
    BenchmarkManifest,
    MethodId,
    NormalizedMetricStatus,
    ProtocolId,
    ResultFamily,
    ResultKey,
    RowCapPolicy,
    UnattainablePolicyResult,
    canonical_config_hash,
    hash_row_ids,
    strict_paired_regression_metrics,
    validate_paired_metric_records,
)
from component_bundle import fit_shared_epistemic_bundle
from unified_uq import RegressionUQ


ALL_METHODS = tuple(MethodId)


def _sha(label):
    return "sha256:" + (label.encode().hex() + "0" * 64)[:64]


def manifest_kwargs(**overrides):
    train = (100, 101, 102, 103, 104, 105)
    calibration = (200, 201)
    test = (300, 301)
    center_config = {"family": "caller_selected_fixture", "params": {"degree": 1}}
    preprocessor_config = {"family": "identity", "numeric_threads": 1}
    values = {
        "schema_version": "benchmark_manifest_v1",
        "protocol": ProtocolId.ALIGNED_SPLIT_V1,
        "result_family": ResultFamily.ALIGNED,
        "dataset_name": "tiny-regression",
        "dataset_content_hash": _sha("dataset"),
        "original_row_order_hash": _sha("row-order"),
        "methods": ALL_METHODS,
        "alpha": "0.2",
        "split_seed": 1729,
        "train_row_ids": train,
        "calibration_row_ids": calibration,
        "test_row_ids": test,
        "tune_row_ids": None,
        "row_cap_policy": RowCapPolicy.UNCAPPED,
        "row_cap": None,
        "center_config": center_config,
        "center_config_hash": canonical_config_hash(center_config),
        "preprocessor_config": preprocessor_config,
        "preprocessor_config_hash": canonical_config_hash(preprocessor_config),
        "preprocessor_fit_row_hash": hash_row_ids(train),
        "b_ep": 4,
        "b_al": 3,
        "center_aggregation_policy": "median",
        "bootstrap_aggregation_policy": ALIGNED_AGGREGATION_POLICY_ID,
        "gamma_policy_id": "aligned_gamma_unconstrained_v1",
        "rank_policy_id": EXACT_RANK_POLICY_ID,
        "rng_policy_id": ALIGNED_RNG_POLICY_ID,
        "aleatoric_learner_policy_hash": _sha("aleatoric-policy"),
        "studentized_learner_policy_hash": _sha("studentized-policy"),
        "metric_policy_id": METRIC_POLICY_ID,
        "split_algorithm_version": "fixture_split_v1",
        "code_version": "fixture-code-v1",
        "config_version": "fixture-config-v1",
        "claim_aligned": True,
        "claim_exact_paper": False,
    }
    values.update(overrides)
    return values


def make_manifest(**overrides):
    return BenchmarkManifest(**manifest_kwargs(**overrides))


class BenchmarkManifestTests(unittest.TestCase):
    def test_primary_manifest_is_deterministic_and_uncapped(self):
        first = make_manifest()
        center_reordered = {"params": {"degree": 1}, "family": "caller_selected_fixture"}
        preprocessor_reordered = {"numeric_threads": 1, "family": "identity"}
        second = make_manifest(
            center_config=center_reordered,
            center_config_hash=canonical_config_hash(center_reordered),
            preprocessor_config=preprocessor_reordered,
            preprocessor_config_hash=canonical_config_hash(preprocessor_reordered),
        )
        self.assertEqual(first.manifest_hash, second.manifest_hash)
        self.assertEqual(first.tune_row_ids, None)
        self.assertIs(first.row_cap_policy, RowCapPolicy.UNCAPPED)
        self.assertIsNone(first.row_cap)

    def test_bad_split_ids_and_missing_required_splits_fail(self):
        cases = (
            ({"train_row_ids": (100, 100)}, "unique|duplicate"),
            ({"calibration_row_ids": (105, 200)}, "overlap|disjoint"),
            ({"test_row_ids": ()}, "test.*nonempty|nonempty.*test"),
            ({"calibration_row_ids": None}, "calibration.*required"),
        )
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                make_manifest(**changes)

    def test_disjoint_sensitivity_requires_tune_and_primary_rejects_it(self):
        with self.assertRaisesRegex(ValueError, "tune.*required"):
            make_manifest(
                protocol=ProtocolId.ALIGNED_SPLIT_DISJOINT_TUNE_SENSITIVITY_V1
            )
        tune = (150, 151)
        disjoint = make_manifest(
            protocol=ProtocolId.ALIGNED_SPLIT_DISJOINT_TUNE_SENSITIVITY_V1,
            tune_row_ids=tune,
        )
        self.assertEqual(disjoint.tune_row_ids, tune)
        with self.assertRaisesRegex(ValueError, "primary|aligned_split_v1|tune"):
            make_manifest(tune_row_ids=tune)

    def test_aligned_rejects_legacy_rng_rank_gamma_caps_and_paper_labels(self):
        cases = (
            ({"rank_policy_id": "legacy_numpy_higher"}, "exact|rank|NumPy"),
            ({"gamma_policy_id": "legacy_binary"}, "legacy|aligned|gamma"),
            ({"rng_policy_id": "source_global_numpy_rng"}, "RNG|rng|global"),
            (
                {"row_cap_policy": RowCapPolicy.DECLARED_CAP, "row_cap": 5000},
                "cap|uncapped",
            ),
            (
                {
                    "protocol": ProtocolId.PAPER_PCS_SOURCE_V1,
                    "result_family": ResultFamily.ALIGNED,
                },
                "paper|aligned|family",
            ),
        )
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                make_manifest(**changes)

    def test_paper_component_plus_extension_cannot_claim_exact_parity(self):
        with self.assertRaisesRegex(ValueError, "exact paper|paper parity|extension"):
            make_manifest(
                protocol=ProtocolId.PAPER_COMPONENT_PLUS_EXTENSION_V1,
                result_family=ResultFamily.PAPER,
                claim_aligned=False,
                claim_exact_paper=True,
                rank_policy_id="paper_component_source_rank_v1",
                rng_policy_id="paper_component_source_rng_v1",
                metric_policy_id="paper_regression_metrics_v1",
            )

    def test_unknown_labels_canonical_hashes_alpha_methods_and_fit_rows_fail(self):
        cases = (
            ({"protocol": "unknown_protocol"}, "protocol|unknown"),
            ({"methods": (MethodId.CLEAR, "unknown_method")}, "method|unknown"),
            ({"methods": (MethodId.CLEAR, MethodId.CLEAR)}, "duplicate"),
            ({"dataset_content_hash": "abc"}, "sha256"),
            ({"alpha": "0.20"}, "canonical"),
            ({"b_ep": True}, "B_ep|b_ep|integer"),
            ({"preprocessor_fit_row_hash": hash_row_ids((100, 101))}, "train|preprocessor"),
        )
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(
                (ValueError, TypeError), message
            ):
                make_manifest(**changes)

    def test_result_keys_include_protocol_and_do_not_collide(self):
        aligned = ResultKey(
            ProtocolId.ALIGNED_SPLIT_V1, "tiny-regression", 7, MethodId.CLEAR
        )
        paper = ResultKey(
            ProtocolId.PAPER_CLEAR_STANDARD_V1, "tiny-regression", 7, MethodId.CLEAR
        )
        self.assertNotEqual(aligned, paper)
        self.assertNotEqual(hash(aligned), hash(paper))


class BundleManifestIdentityTests(unittest.TestCase):
    def _bundle(self):
        X_train = np.arange(12.0).reshape(6, 2)
        y_train = X_train[:, 0] - 0.5 * X_train[:, 1]
        X_calib = np.arange(12.0, 16.0).reshape(2, 2)
        X_test = np.arange(16.0, 20.0).reshape(2, 2)
        indices = np.array(
            [
                [0, 0, 1, 1, 2, 2],
                [3, 3, 4, 4, 5, 5],
                [0, 0, 2, 2, 4, 4],
                [1, 1, 3, 3, 5, 5],
            ]
        )
        manifest = make_manifest()
        bundle = fit_shared_epistemic_bundle(
            X_train,
            y_train,
            X_calib,
            X_test,
            center_estimator=LinearRegression(),
            alpha="0.2",
            n_bootstraps=4,
            seed=1729,
            bootstrap_indices=indices,
            estimator_seeds=np.array([11, 22, 33, 44]),
            manifest=manifest,
        )
        return manifest, bundle

    def test_bundle_attachment_retains_and_validates_exact_manifest_identity(self):
        manifest, bundle = self._bundle()
        self.assertTrue(manifest.validate_bundle(bundle))
        assert_array_equal(bundle.train_row_ids, manifest.train_row_ids)
        assert_array_equal(bundle.calibration_row_ids, manifest.calibration_row_ids)
        assert_array_equal(bundle.test_row_ids, manifest.test_row_ids)
        self.assertEqual(bundle.row_id_hashes["test"], hash_row_ids(manifest.test_row_ids))
        self.assertEqual(bundle.manifest_hash, manifest.manifest_hash)

    def test_bundle_mismatches_fail_before_policy_evaluation(self):
        manifest, bundle = self._bundle()
        bad_bundles = (
            (replace(bundle, test_row_ids=bundle.test_row_ids[::-1]), "test.*order|row"),
            (replace(bundle, alpha="0.1"), "alpha"),
            (replace(bundle, n_bootstraps=5), "B_ep|bootstrap"),
            (
                replace(bundle, bootstrap_aggregation_policy="linear_quantiles"),
                "aggregation",
            ),
        )
        for bad, message in bad_bundles:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                manifest.validate_bundle(bad)

        bad = replace(bundle, test_row_ids=bundle.test_row_ids[::-1])
        policy = RegressionUQ(method="additive", alpha="0.2")
        with self.assertRaisesRegex(ValueError, "test.*order|row"):
            policy.calibrate_from_bundle(np.zeros(2), bad)


class StrictPairedMetricTests(unittest.TestCase):
    def _metric(self, **overrides):
        row_ids = (10, 11, 12)
        args = {
            "y_test": np.array([0.0, 2.0, 4.0]),
            "intervals": np.array([[-1.0, 1.0], [1.0, 3.0], [5.0, 6.0]]),
            "test_row_ids": row_ids,
            "alpha": "0.2",
            "expected_test_row_hash": hash_row_ids(row_ids),
            "protocol": ProtocolId.ALIGNED_SPLIT_V1,
            "method": MethodId.PCS_UQ,
            "dataset": "tiny-regression",
            "seed": 1729,
            "manifest_hash": _sha("manifest"),
        }
        args.update(overrides)
        return strict_paired_regression_metrics(**args)

    def test_tiny_metrics_match_independent_hand_calculations(self):
        result = self._metric()
        self.assertAlmostEqual(result.marginal_coverage, 2 / 3)
        self.assertAlmostEqual(result.mean_width, 5 / 3)
        self.assertAlmostEqual(result.median_width, 2.0)
        self.assertAlmostEqual(result.mean_width_scaled, 5 / 12)
        self.assertAlmostEqual(result.median_width_scaled, 0.5)
        self.assertAlmostEqual(result.two_sided_pinball_loss, 0.25)
        self.assertAlmostEqual(result.interval_score, 5.0)
        self.assertEqual(result.response_range, 4.0)
        self.assertIs(result.normalized_metric_status, NormalizedMetricStatus.DEFINED)
        self.assertEqual(result.n_test_expected, 3)
        self.assertEqual(result.n_test_evaluated, 3)

    def test_any_invalid_row_fails_the_entire_call_with_row_diagnostics(self):
        base_y = np.array([0.0, 2.0, 4.0])
        base_intervals = np.array([[-1.0, 1.0], [1.0, 3.0], [5.0, 6.0]])
        bad_y = base_y.copy()
        bad_y[1] = np.nan
        bad_inf = base_intervals.copy()
        bad_inf[1, 1] = np.inf
        crossed = base_intervals.copy()
        crossed[2] = [7.0, 6.0]
        cases = (
            ({"y_test": bad_y}, "11|NaN|nonfinite"),
            ({"intervals": bad_inf}, "11|inf|nonfinite"),
            ({"intervals": crossed}, "12|crossed|upper"),
            ({"y_test": base_y[:-1]}, "length|3|2"),
            ({"intervals": base_intervals[:-1]}, "length|3|2"),
            (
                {
                    "test_row_ids": (12, 11, 10),
                    "expected_test_row_hash": hash_row_ids((10, 11, 12)),
                },
                "hash|order|row",
            ),
        )
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                self._metric(**changes)

    def test_separate_lower_upper_inputs_are_strict_too(self):
        result = strict_paired_regression_metrics(
            y_test=[0.0, 2.0, 4.0],
            lower=[-1.0, 1.0, 5.0],
            upper=[1.0, 3.0, 6.0],
            test_row_ids=(10, 11, 12),
            alpha="0.2",
            expected_test_row_hash=hash_row_ids((10, 11, 12)),
            protocol=ProtocolId.ALIGNED_SPLIT_V1,
            method=MethodId.CLEAR,
            dataset="tiny-regression",
            seed=1729,
            manifest_hash=_sha("manifest"),
        )
        self.assertAlmostEqual(result.interval_score, 5.0)

    def test_zero_response_range_has_typed_undefined_normalization(self):
        row_ids = (20, 21)
        result = self._metric(
            y_test=np.array([2.0, 2.0]),
            intervals=np.array([[1.0, 3.0], [2.0, 4.0]]),
            test_row_ids=row_ids,
            expected_test_row_hash=hash_row_ids(row_ids),
        )
        self.assertEqual(result.mean_width, 2.0)
        self.assertEqual(result.median_width, 2.0)
        self.assertEqual(result.marginal_coverage, 1.0)
        self.assertEqual(result.response_range, 0.0)
        self.assertIsNone(result.mean_width_scaled)
        self.assertIsNone(result.median_width_scaled)
        self.assertIs(
            result.normalized_metric_status,
            NormalizedMetricStatus.UNDEFINED_ZERO_RESPONSE_RANGE,
        )
        self.assertEqual(result.n_test_expected, result.n_test_evaluated)

    def test_unattainable_result_is_typed_and_not_a_finite_metric_record(self):
        record = UnattainablePolicyResult(
            protocol=ProtocolId.ALIGNED_SPLIT_V1,
            method=MethodId.PCS_UQ,
            dataset="tiny-regression",
            seed=1729,
            alpha="0.01",
            test_row_hash=hash_row_ids((10, 11, 12)),
            manifest_hash=_sha("manifest"),
            reason="exact rank n+1 requires an infinite multiplier",
        )
        with self.assertRaisesRegex(TypeError, "finite|unattainable"):
            validate_paired_metric_records([record])

    def test_declared_method_pairing_and_every_identity_mismatch(self):
        records = [self._metric(method=method) for method in ALL_METHODS]
        accepted = validate_paired_metric_records(
            records, expected_methods=ALL_METHODS
        )
        self.assertEqual(len(accepted), len(ALL_METHODS))
        self.assertTrue(
            all(r.n_test_expected == r.n_test_evaluated for r in accepted)
        )

        alterations = (
            (0, {"test_row_hash": hash_row_ids((10, 12, 11))}, "row hash|test_row_hash"),
            (0, {"response_range": 999.0}, "response.*range|denominator"),
            (0, {"dataset": "another-dataset"}, "dataset"),
            (0, {"seed": 999}, "seed"),
            (
                0,
                {"protocol": ProtocolId.ALIGNED_SPLIT_DISJOINT_TUNE_SENSITIVITY_V1},
                "protocol",
            ),
        )
        for index, changes, message in alterations:
            changed = list(records)
            changed[index] = replace(changed[index], **changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                validate_paired_metric_records(changed)

        with self.assertRaisesRegex(ValueError, "duplicate.*key|duplicate.*method"):
            validate_paired_metric_records(records + [records[0]])
        duplicate_method = list(records)
        duplicate_method[-1] = replace(
            duplicate_method[-1], method=MethodId.PCS_UQ
        )
        with self.assertRaisesRegex(ValueError, "duplicate.*key|duplicate.*method"):
            validate_paired_metric_records(duplicate_method)

        missing = records[:-1]
        with self.assertRaisesRegex(ValueError, "method.*set|missing"):
            validate_paired_metric_records(missing, expected_methods=ALL_METHODS)


if __name__ == "__main__":
    unittest.main()
