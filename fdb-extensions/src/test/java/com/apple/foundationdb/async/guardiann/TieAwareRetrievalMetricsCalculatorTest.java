/*
 * TieAwareRetrievalMetricsCalculatorTest.java
 *
 * This source file is part of the FoundationDB open source project
 *
 * Copyright 2015-2026 Apple Inc. and the FoundationDB project authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.apple.foundationdb.async.guardiann;

import com.apple.foundationdb.async.common.CommonTestHelpers;
import com.apple.foundationdb.async.common.PrimaryKeyAndVector;
import com.apple.foundationdb.async.common.PrimaryKeyVectorAndDistance;
import com.apple.foundationdb.linear.DoubleRealVector;
import com.apple.foundationdb.linear.Metric;
import com.apple.foundationdb.linear.RealVector;
import com.apple.foundationdb.tuple.Tuple;
import org.junit.jupiter.api.Test;

import javax.annotation.Nonnull;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.ToDoubleFunction;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * Unit tests for {@link TieAwareRetrievalMetricsCalculator}: its recall against the tie-aware rule it follows, the
 * substitution of tied records for nDCG and Kendall similarity, its agreement with
 * {@link PrimaryKeyRetrievalMetricsCalculator} without ties, and the dynamic computation.
 */
class TieAwareRetrievalMetricsCalculatorTest {
    private static final Metric METRIC = Metric.EUCLIDEAN_METRIC;
    /** The query: records at {@code (x, 0)} are at distance {@code x} from it. */
    private static final RealVector QUERY = vector(0.0d);
    private static final List<Tuple> TRUTH = keys(1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    private static final PrimaryKeyRetrievalMetricsCalculator BY_PRIMARY_KEY =
            new PrimaryKeyRetrievalMetricsCalculator();

    @Test
    void duplicateOfTheFarthestRecordCountsAsIt() {
        // 101 is a duplicate of 10, returned in its place.
        final TieAwareRetrievalMetricsCalculator calculator = calculatorOver(records(Map.of(101, 10.0d)));
        final List<Tuple> results = keys(1, 2, 3, 4, 5, 6, 7, 8, 9, 101);

        // Tie-aware, everything is found in order; by primary key, 10 is missed.
        assertThat(calculator.computeQuery(QUERY, TRUTH, results, 10))
                .isEqualTo(new QueryRetrievalMetrics(1.0d, 0.9d, 1.0d, 1.0d));
        assertThat(BY_PRIMARY_KEY.computeQuery(QUERY, TRUTH, results, 10).recall()).isEqualTo(0.9d);
    }

    @Test
    void duplicateOfAMiddleRecordTakesItsPlace() {
        // 103 is a duplicate of 3, returned where 3 would be.
        final TieAwareRetrievalMetricsCalculator calculator = calculatorOver(records(Map.of(103, 3.0d)));

        assertThat(calculator.computeQuery(QUERY, TRUTH, keys(1, 2, 103, 4, 5, 6, 7, 8, 9, 10), 10))
                .isEqualTo(new QueryRetrievalMetrics(1.0d, 0.9d, 1.0d, 1.0d));
    }

    @Test
    void onlyDistancesWithinTheToleranceAreTied() {
        // 102 is within epsilon of 10's distance; 104 is not.
        final TieAwareRetrievalMetricsCalculator calculator =
                calculatorOver(records(Map.of(102, 10.0d + 5.0e-7, 104, 10.001d)));

        assertThat(calculator.computeQuery(QUERY, TRUTH, keys(1, 2, 3, 4, 5, 6, 7, 8, 9, 102), 10).recall())
                .isEqualTo(1.0d);
        assertThat(calculator.computeQuery(QUERY, TRUTH, keys(1, 2, 3, 4, 5, 6, 7, 8, 9, 104), 10))
                .isEqualTo(BY_PRIMARY_KEY.computeQuery(QUERY, TRUTH, keys(1, 2, 3, 4, 5, 6, 7, 8, 9, 104), 10));
    }

    @Test
    void tiedRecordsInEitherOrderAreInOrder() {
        // 5 and 6 are tied (both at distance 5), returned 6 before 5.
        final Map<Tuple, RealVector> records = records(Map.of());
        records.put(key(6), vector(5.0d));
        final TieAwareRetrievalMetricsCalculator calculator = calculatorOver(records);
        final List<Tuple> results = keys(1, 2, 3, 4, 6, 5, 7, 8, 9, 10);

        assertThat(calculator.computeQuery(QUERY, TRUTH, results, 10))
                .isEqualTo(new QueryRetrievalMetrics(1.0d, 1.0d, 1.0d, 1.0d));
        assertThat(BY_PRIMARY_KEY.computeQuery(QUERY, TRUTH, results, 10).kendallSimilarity()).isLessThan(1.0d);
    }

    @Test
    void idRecallIsAgainstTheNearestOfTheGroundTruth() {
        // The ground truth lists 5 first, but by distance its 3 nearest are 1, 2 and 3: all of them are found.
        final TieAwareRetrievalMetricsCalculator calculator = calculatorOver(records(Map.of()));
        final List<Tuple> truth = keys(5, 1, 2, 3);
        final List<Tuple> results = keys(1, 2, 3);

        final QueryRetrievalMetrics metrics = calculator.computeQuery(QUERY, truth, results, 3);
        assertThat(metrics.recall()).isEqualTo(1.0d);
        assertThat(metrics.idRecall()).isEqualTo(1.0d);
        // By primary key, the first 3 of the ground truth as given count: 5 is missed.
        assertThat(BY_PRIMARY_KEY.computeQuery(QUERY, truth, results, 3).idRecall()).isEqualTo(2.0d / 3.0d);
    }

    @Test
    void recordThatIsNotLiveNeverCounts() {
        final TieAwareRetrievalMetricsCalculator calculator = calculatorOver(records(Map.of()));
        final List<Tuple> results = keys(1, 2, 3, 4, 5, 6, 7, 8, 9, 999);

        assertThat(calculator.computeQuery(QUERY, TRUTH, results, 10))
                .isEqualTo(BY_PRIMARY_KEY.computeQuery(QUERY, TRUTH, results, 10));
    }

    @Test
    void groundTruthRecordsNeedTheirVectors() {
        final TieAwareRetrievalMetricsCalculator calculator = calculatorOver(records(Map.of()));

        assertThatThrownBy(() -> calculator.computeQuery(QUERY, keys(1, 999), keys(1), 2))
                .isInstanceOf(IllegalStateException.class);
    }

    @Test
    void withoutTiesItMatchesThePrimaryKeyCalculator() {
        final TieAwareRetrievalMetricsCalculator calculator = calculatorOver(records(Map.of()));
        final List<List<Tuple>> resultLists = List.of(TRUTH, keys(10, 1, 2, 3, 4, 5, 6, 7, 8, 9),
                keys(1, 5, 3, 4, 101, 6, 7, 102, 9, 10), keys(1, 101, 3, 4, 102, 6, 7, 5, 9, 10),
                keys(1, 1, 2, 3, 4, 5, 6, 7, 8, 9), keys(101, 102, 103), List.of());

        for (final List<Tuple> results : resultLists) {
            assertThat(calculator.computeQuery(QUERY, TRUTH, results, 10))
                    .as("results %s", results)
                    .isEqualTo(BY_PRIMARY_KEY.computeQuery(QUERY, TRUTH, results, 10));
        }
    }

    @Test
    void recallsFollowTheTieAwareRecallRule() {
        final Random random = new Random(0xdecafL);
        final Metric metric = Metric.EUCLIDEAN_SQUARE_METRIC;
        final List<PrimaryKeyAndVector> base = new ArrayList<>(CommonTestHelpers.randomVectors(random, 4, 300));
        // Duplicates, under other primary keys, of some of the records.
        for (int i = 0; i < 60; i++) {
            base.add(new PrimaryKeyAndVector(Tuple.from(1_000L + i), base.get(random.nextInt(300)).vector()));
        }
        final Map<Tuple, RealVector> records = GuardiannTestHelpers.activeMapOf(base);
        final TieAwareRetrievalMetricsCalculator calculator =
                TieAwareRetrievalMetricsCalculator.overRecords(metric, records);
        final int k = 20;

        for (int q = 0; q < 50; q++) {
            final RealVector query = base.get(random.nextInt(base.size())).vector();
            final List<Tuple> truth = GuardiannTestHelpers.bruteForceTopK(metric, query, records, k).stream()
                    .map(PrimaryKeyVectorAndDistance::primaryKey)
                    .toList();
            // At most k results: hits, records that are not live, and random (possibly duplicate) records.
            final List<Tuple> results = new ArrayList<>();
            for (int i = 0; i < k; i++) {
                final int choice = random.nextInt(3);
                results.add(choice == 0 ? truth.get(random.nextInt(k))
                            : choice == 1 ? Tuple.from(5_000L + random.nextInt(10))
                              : base.get(random.nextInt(base.size())).primaryKey());
            }

            final ToDoubleFunction<Tuple> distance = primaryKey -> {
                final RealVector vector = records.get(primaryKey);
                return vector == null ? Double.POSITIVE_INFINITY : metric.distance(query, vector);
            };
            final QueryRetrievalMetrics metrics = calculator.computeQuery(query, truth, results, k);
            assertThat(new Recalls(metrics.recall(), metrics.idRecall()))
                    .as("query %d", q)
                    .isEqualTo(tieAwareRecallRule(truth, results, k, distance));
        }
    }

    @Test
    void computeDynamicScoresExactSearchAsPerfect() {
        final Random random = new Random(0x5eedL);
        final List<PrimaryKeyAndVector> base = CommonTestHelpers.randomVectors(random, 8, 300);
        final Map<Tuple, RealVector> active = GuardiannTestHelpers.activeMapOf(base);
        final Metric metric = Metric.EUCLIDEAN_SQUARE_METRIC;

        final RetrievalMetrics metrics = TieAwareRetrievalMetricsCalculator.overRecords(metric, active)
                .computeDynamic((query, k) -> GuardiannTestHelpers.bruteForceTopK(metric, query, active, k).stream()
                                .map(PrimaryKeyVectorAndDistance::primaryKey)
                                .toList(),
                        metric, List.of(base.get(0).vector(), base.get(1).vector()), active, 20);

        assertThat(metrics.countedQueries()).isEqualTo(2);
        assertThat(metrics.meanRecall()).isEqualTo(1.0d);
        assertThat(metrics.meanIdRecall()).isEqualTo(1.0d);
        assertThat(metrics.meanNdcg()).isEqualTo(1.0d);
        assertThat(metrics.meanKendallSimilarity()).isEqualTo(1.0d);
    }

    /**
     * An independent statement of the tie-aware recall rule: the reference set is the ground truth's {@code k}
     * nearest records, and a distinct result is a hit if it is one of them or its distance to the query is at most
     * the farthest one's distance plus {@code 1e-6}. Recall is {@code min(hits, k) / k}; the id-based recall is the
     * share of the reference set among the distinct results.
     */
    @Nonnull
    private static Recalls tieAwareRecallRule(@Nonnull final List<Tuple> truth, @Nonnull final List<Tuple> results,
                                             final int k, @Nonnull final ToDoubleFunction<Tuple> distance) {
        record Scored(Tuple id, double distance) { }

        final List<Scored> nearest = truth.stream()
                .map(id -> new Scored(id, distance.applyAsDouble(id)))
                .sorted(Comparator.comparingDouble(Scored::distance))
                .limit(k)
                .collect(Collectors.toList());
        final double threshold = nearest.get(k - 1).distance() + 1e-6;
        final Set<Tuple> nearestIds = nearest.stream().map(Scored::id).collect(Collectors.toSet());
        final Set<Tuple> distinct = new LinkedHashSet<>(results);
        final long hits = distinct.stream()
                .filter(id -> nearestIds.contains(id) || distance.applyAsDouble(id) <= threshold)
                .count();
        final long idHits = distinct.stream().filter(nearestIds::contains).count();
        return new Recalls((double) Math.min(hits, k) / k, (double) idHits / k);
    }

    /** The tie-aware and the id-based recall of one search. */
    private record Recalls(double recall, double idRecall) {
    }

    /** Records 1 to 10 at distances 1 to 10 from the query, plus the given extra records at the given distances. */
    @Nonnull
    private static Map<Tuple, RealVector> records(@Nonnull final Map<Integer, Double> extras) {
        final Map<Tuple, RealVector> records = new HashMap<>();
        for (int i = 1; i <= 10; i++) {
            records.put(key(i), vector(i));
        }
        extras.forEach((id, distance) -> records.put(key(id), vector(distance)));
        return records;
    }

    @Nonnull
    private static TieAwareRetrievalMetricsCalculator calculatorOver(@Nonnull final Map<Tuple, RealVector> records) {
        return TieAwareRetrievalMetricsCalculator.overRecords(METRIC, records);
    }

    @Nonnull
    private static List<Tuple> keys(final int... ids) {
        return IntStream.of(ids).mapToObj(TieAwareRetrievalMetricsCalculatorTest::key).toList();
    }

    @Nonnull
    private static Tuple key(final int id) {
        return Tuple.from((long) id);
    }

    /** The vector {@code (x, 0)}, at distance {@code x} from the query. */
    @Nonnull
    private static RealVector vector(final double x) {
        return new DoubleRealVector(new double[] {x, 0.0d});
    }
}
