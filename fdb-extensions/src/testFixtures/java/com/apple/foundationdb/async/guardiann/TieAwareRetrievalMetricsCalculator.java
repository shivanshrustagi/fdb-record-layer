/*
 * TieAwareRetrievalMetricsCalculator.java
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

import com.apple.foundationdb.linear.Metric;
import com.apple.foundationdb.linear.RealVector;
import com.apple.foundationdb.tuple.Tuple;
import com.google.common.base.Preconditions;

import javax.annotation.Nonnull;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.function.ToDoubleFunction;

/**
 * A {@link RetrievalMetricsCalculator} that does not penalize a search for returning a different record at the same
 * distance as a ground-truth record.
 *
 * <p>A dataset may contain duplicate vectors (or distinct vectors equidistant from a query) under different primary
 * keys. The ground truth lists one of them arbitrarily, so returning another is not a mistake, yet
 * {@link PrimaryKeyRetrievalMetricsCalculator} counts it as a miss. To recognize such ties, this calculator looks up
 * each record's original vector and computes its exact distance to the query with a {@link Metric}.
 *
 * <p>Per query:
 * <ul>
 *     <li>{@code G}, the reference set: the ground-truth records, re-sorted by exact distance to the query and cut to
 *     the first {@code k}. The order of the given ground truth is ignored.</li>
 *     <li>{@code t}: the distance of the farthest record of {@code G}.</li>
 *     <li>Two distances are <em>tied</em> if they differ by at most {@code epsilon} ({@link #EPSILON} unless
 *     given).</li>
 *     <li>{@code R}: the first {@code k} distinct results.</li>
 * </ul>
 *
 * <p><b>Recall</b>: a result is a hit if it is in {@code G} or its distance to the query is at most
 * {@code t + epsilon}. Recall is {@code min(hits, |G|) / |G|}.
 *
 * <p><b>Id-based recall</b>: the share of {@code G} found by primary key alone, {@code |R ∩ G| / |G|}, ties ignored.
 * Next to recall, the gap between the two is how much of the recall comes from tied records.
 *
 * <p><b>nDCG and Kendall similarity</b>: the result list is rewritten, then scored by
 * {@link PrimaryKeyRetrievalMetricsCalculator} against {@code G}:
 * <ol>
 *     <li>A result not in {@code G} whose distance is tied with a record of {@code G} that the search did not return
 *     is renamed to that record.</li>
 *     <li>Within each group of tied records of {@code G}, the results are reordered to follow {@code G}'s order, so
 *     returning tied records in a different order is not penalized.</li>
 * </ol>
 * A result can count toward recall but score as outside {@code G} here: e.g. when there are more tied results than
 * tied records of {@code G} to rename them to.
 *
 * <p>If no distances are tied and the ground truth is exact under {@code metric}, all the metrics equal those of
 * {@link PrimaryKeyRetrievalMetricsCalculator}.
 *
 * <p>For ground truth over the live records ({@link #computeDynamic}), pass the same metric and live records, e.g.
 * {@code TieAwareRetrievalMetricsCalculator.overRecords(metric, active)}. For a dataset's ground-truth file
 * ({@link #compute}), pass the dataset's base vectors and the metric the file was computed with.
 */
public final class TieAwareRetrievalMetricsCalculator implements RetrievalMetricsCalculator {
    /**
     * The default {@code epsilon}: the largest difference at which two distances still count as tied, absorbing
     * floating-point rounding. It is absolute, so a metric with large distances (e.g. squared Euclidean over large
     * vectors) may need a larger one.
     */
    public static final double EPSILON = 1e-6;

    @Nonnull
    private final Metric metric;
    @Nonnull
    private final Function<Tuple, ? extends RealVector> vectors;
    private final double epsilon;
    @Nonnull
    private final PrimaryKeyRetrievalMetricsCalculator primaryKeyCalculator =
            new PrimaryKeyRetrievalMetricsCalculator();

    /**
     * Creates a calculator that measures the distance from the query to a record's vector by {@code metric}, treating
     * distances within {@link #EPSILON} as tied.
     *
     * @param metric the distance metric, normally the one the ground truth was computed with
     * @param vectors looks up a record's original vector by primary key; returns {@code null} if the record is not live
     */
    public TieAwareRetrievalMetricsCalculator(@Nonnull final Metric metric,
                                              @Nonnull final Function<Tuple, ? extends RealVector> vectors) {
        this(metric, vectors, EPSILON);
    }

    /**
     * Creates a calculator that measures the distance from the query to a record's vector by {@code metric}, treating
     * distances within {@code epsilon} as tied.
     *
     * @param metric the distance metric, normally the one the ground truth was computed with
     * @param vectors looks up a record's original vector by primary key; returns {@code null} if the record is not live
     * @param epsilon the largest difference at which two distances still count as tied; not negative
     */
    public TieAwareRetrievalMetricsCalculator(@Nonnull final Metric metric,
                                              @Nonnull final Function<Tuple, ? extends RealVector> vectors,
                                              final double epsilon) {
        Preconditions.checkArgument(epsilon >= 0.0d, "epsilon must not be negative");
        this.metric = metric;
        this.vectors = vectors;
        this.epsilon = epsilon;
    }

    /**
     * Creates a calculator that looks up vectors in {@code records} (e.g. the records live in the index), treating
     * distances within {@link #EPSILON} as tied. A primary key missing from {@code records} is not live.
     *
     * @param metric the distance metric, normally that of the index
     * @param records the records' original vectors by primary key; read on each call, not copied
     * @return the calculator
     */
    @Nonnull
    public static TieAwareRetrievalMetricsCalculator overRecords(
            @Nonnull final Metric metric, @Nonnull final Map<Tuple, ? extends RealVector> records) {
        return new TieAwareRetrievalMetricsCalculator(metric, records::get);
    }

    /**
     * {@inheritDoc}
     *
     * <p>Unlike the general contract, the whole ground truth is re-sorted by exact distance to {@code query} before it
     * is cut to {@code k}, so its given order does not matter. Every ground-truth record must have a vector. Each
     * record's vector is looked up at most once per call.
     *
     * @throws IllegalStateException if a ground-truth record has no vector
     */
    @Nonnull
    @Override
    public QueryRetrievalMetrics computeQuery(@Nonnull final RealVector query,
                                              @Nonnull final List<Tuple> groundTruth,
                                              @Nonnull final List<Tuple> results,
                                              final int k) {
        // The distance of each record looked at, so that each vector is looked up once (it may be read from disk).
        final Map<Tuple, Double> distances = new HashMap<>();
        final ToDoubleFunction<Tuple> distanceOf =
                primaryKey -> distances.computeIfAbsent(primaryKey, key -> distance(query, key));

        // The ground truth of the query, nearest first; the k nearest are the reference set.
        final List<Scored> nearest = new ArrayList<>(groundTruth.size());
        for (final Tuple primaryKey : groundTruth) {
            final double distance = distanceOf.applyAsDouble(primaryKey);
            Preconditions.checkState(distance != Double.POSITIVE_INFINITY, "no vector for ground-truth record %s",
                    primaryKey);
            nearest.add(new Scored(primaryKey, distance));
        }
        nearest.sort(Comparator.comparingDouble(Scored::distance));
        if (nearest.size() > k) {
            nearest.subList(k, nearest.size()).clear();
        }
        if (nearest.isEmpty()) {
            return QueryRetrievalMetrics.UNDEFINED;
        }
        final double threshold = nearest.get(nearest.size() - 1).distance() + epsilon;
        final Set<Tuple> nearestIds = new HashSet<>();
        for (final Scored scored : nearest) {
            nearestIds.add(scored.primaryKey());
        }
        final List<Tuple> distinctResults = results.stream().distinct().limit(k).toList();

        // Recall: a result is a hit if it is in the reference set, or if it is no farther from the query than the
        // reference set's farthest record (plus epsilon). Id-based recall: only the first kind counts.
        long hits = 0L;
        long idHits = 0L;
        for (final Tuple primaryKey : distinctResults) {
            if (nearestIds.contains(primaryKey)) {
                hits++;
                idHits++;
            } else if (distanceOf.applyAsDouble(primaryKey) <= threshold) {
                hits++;
            }
        }
        final double recall = (double) Math.min(hits, nearest.size()) / nearest.size();
        final double idRecall = (double) idHits / nearest.size();

        // nDCG and Kendall similarity: the results with tied records substituted, scored by primary key.
        final List<Tuple> nearestKeys = nearest.stream().map(Scored::primaryKey).toList();
        final List<Tuple> substitutedResults =
                substituteTies(distanceOf, nearest, nearestIds, distinctResults, results, k);
        final QueryRetrievalMetrics byPrimaryKey =
                primaryKeyCalculator.computeQuery(query, nearestKeys, substitutedResults, k);
        return new QueryRetrievalMetrics(recall, idRecall, byPrimaryKey.ndcg(), byPrimaryKey.kendallSimilarity());
    }

    /**
     * Rewrites the first {@code k} results (repeats included) so that tied records count as the ground-truth records
     * they tie with:
     * <ol>
     *     <li>A result in {@code nearest} keeps its own rank.</li>
     *     <li>Any other result takes the lowest rank not yet taken whose distance is tied with its own, if any;
     *     otherwise it is left as is.</li>
     *     <li>Within each group of tied ranks, the taken ranks are reassigned in the order the results were returned,
     *     so the order among tied records is never counted as wrong.</li>
     * </ol>
     */
    @Nonnull
    private List<Tuple> substituteTies(@Nonnull final ToDoubleFunction<Tuple> distanceOf,
                                       @Nonnull final List<Scored> nearest,
                                       @Nonnull final Set<Tuple> nearestIds, @Nonnull final List<Tuple> distinctResults,
                                       @Nonnull final List<Tuple> results, final int k) {
        // The rank of each listed record, and the group of tied ranks each rank belongs to: consecutive ranks whose
        // distances are within epsilon are in the same group.
        final Map<Tuple, Integer> ranks = new HashMap<>();
        final int[] groups = new int[nearest.size()];
        for (int rank = 0; rank < nearest.size(); rank++) {
            ranks.put(nearest.get(rank).primaryKey(), rank);
            final boolean tiedWithPrevious =
                    rank > 0 && nearest.get(rank).distance() - nearest.get(rank - 1).distance() <= epsilon;
            groups[rank] = rank == 0 ? 0 : groups[rank - 1] + (tiedWithPrevious ? 0 : 1);
        }

        // First, every result the reference set lists takes its own rank.
        final int[] rankOfResult = new int[distinctResults.size()];
        final boolean[] taken = new boolean[nearest.size()];
        for (int i = 0; i < distinctResults.size(); i++) {
            final Integer rank = ranks.get(distinctResults.get(i));
            rankOfResult[i] = rank == null ? -1 : rank;
            if (rank != null) {
                taken[rank] = true;
            }
        }
        // Then every other result within epsilon of a rank not taken takes the lowest such rank.
        for (int i = 0; i < distinctResults.size(); i++) {
            if (rankOfResult[i] >= 0) {
                continue;
            }
            final double distance = distanceOf.applyAsDouble(distinctResults.get(i));
            for (int rank = 0; rank < nearest.size(); rank++) {
                if (!taken[rank] && Math.abs(nearest.get(rank).distance() - distance) <= epsilon) {
                    rankOfResult[i] = rank;
                    taken[rank] = true;
                    break;
                }
            }
        }

        // Within each group of tied ranks, hand the ranks taken to the results in the order they were returned.
        final Map<Integer, List<Integer>> resultsByGroup = new HashMap<>();
        for (int i = 0; i < distinctResults.size(); i++) {
            if (rankOfResult[i] >= 0) {
                resultsByGroup.computeIfAbsent(groups[rankOfResult[i]], group -> new ArrayList<>()).add(i);
            }
        }
        for (final List<Integer> resultIndices : resultsByGroup.values()) {
            final List<Integer> groupRanks = new ArrayList<>(resultIndices.size());
            for (final int i : resultIndices) {
                groupRanks.add(rankOfResult[i]);
            }
            groupRanks.sort(Comparator.naturalOrder());
            for (int j = 0; j < resultIndices.size(); j++) {
                rankOfResult[resultIndices.get(j)] = groupRanks.get(j);
            }
        }

        // Rewrite the first k results as returned, repeats included, with the substitutes.
        final Map<Tuple, Tuple> substitutes = new HashMap<>();
        for (int i = 0; i < distinctResults.size(); i++) {
            final Tuple result = distinctResults.get(i);
            substitutes.put(result, rankOfResult[i] >= 0 ? nearest.get(rankOfResult[i]).primaryKey() : result);
        }
        final List<Tuple> firstK = results.subList(0, Math.min(k, results.size()));
        final List<Tuple> substituted = new ArrayList<>(firstK.size());
        for (final Tuple result : firstK) {
            substituted.add(substitutes.getOrDefault(result, result));
        }
        return substituted;
    }

    /** The exact distance of a record to {@code query}; infinite if there is no vector for it (it is not live). */
    private double distance(@Nonnull final RealVector query, @Nonnull final Tuple primaryKey) {
        final RealVector vector = vectors.apply(primaryKey);
        return vector == null ? Double.POSITIVE_INFINITY : metric.distance(query, vector);
    }

    /** A record of the ground truth and its exact distance to the query. */
    private record Scored(@Nonnull Tuple primaryKey, double distance) {
    }
}
