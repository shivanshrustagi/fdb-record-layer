/*
 * GuardiannVectorIndexTest.java
 *
 * This source file is part of the FoundationDB open source project
 *
 * Copyright 2025 Apple Inc. and the FoundationDB project authors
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

package com.apple.foundationdb.record.provider.foundationdb.indexes;

import com.apple.foundationdb.linear.HalfRealVector;
import com.apple.foundationdb.linear.Metric;
import com.apple.foundationdb.record.IndexFetchMethod;
import com.apple.foundationdb.record.RecordCursorIterator;
import com.apple.foundationdb.record.RecordMetaData;
import com.apple.foundationdb.record.metadata.Index;
import com.apple.foundationdb.record.metadata.IndexOptions;
import com.apple.foundationdb.record.provider.common.StoreTimer;
import com.apple.foundationdb.record.provider.foundationdb.FDBQueriedRecord;
import com.apple.foundationdb.record.provider.foundationdb.FDBRecordContext;
import com.apple.foundationdb.record.provider.foundationdb.FDBStoreTimer;
import com.apple.foundationdb.record.provider.foundationdb.VectorIndexScanOptions;
import com.apple.foundationdb.record.query.plan.QueryPlanConstraint;
import com.apple.foundationdb.record.query.plan.cascades.typing.Type;
import com.apple.foundationdb.record.query.plan.plans.RecordQueryFetchFromPartialRecordPlan;
import com.apple.foundationdb.record.query.plan.plans.RecordQueryIndexPlan;
import com.apple.foundationdb.record.vector.TestRecordsVectorsProto.VectorRecord;
import com.apple.test.RandomSeedSource;
import com.google.common.collect.ImmutableMap;
import com.google.protobuf.Message;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;

import javax.annotation.Nonnull;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Random;
import java.util.Set;
import java.util.stream.Collectors;

import static com.apple.foundationdb.record.metadata.Key.Expressions.field;
import static org.assertj.core.api.Assertions.assertThat;

/**
 * Vector index tests against the Guardiann engine. The behavioral scenarios are inherited from
 * {@link VectorIndexEngineTestSuite}; this class pins the engine to Guardiann and adds the Guardiann-specific
 * option-evolution validation.
 *
 * <p>The cluster-size knobs are tuned so that each partition forms a handful of clusters (rather than one giant cluster or
 * the production-sized defaults), which exercises Guardiann's multi-cluster search/replication paths while staying well
 * within {@code searchMaxClusters} so recall stays high on these small, uniformly-random test datasets.
 */
class GuardiannVectorIndexTest extends VectorIndexEngineTestSuite {
    @Nonnull
    @Override
    protected Map<String, String> indexOptions() {
        return ImmutableMap.<String, String>builder()
                .put(IndexOptions.VECTOR_ENGINE, VectorIndexEngineKind.GUARDIANN.name())
                .put(IndexOptions.VECTOR_METRIC, Metric.EUCLIDEAN_METRIC.name())
                .put(IndexOptions.VECTOR_NUM_DIMENSIONS, "128")
                .put(IndexOptions.GUARDIANN_PRIMARY_CLUSTER_MAX, "200")
                .put(IndexOptions.GUARDIANN_PRIMARY_CLUSTER_MIN, "20")
                .put(IndexOptions.GUARDIANN_DETERMINISTIC_RANDOMNESS, "true")
                .put(IndexOptions.GUARDIANN_WRITE_APPENDABLE_CENTROID_NODES, "true")
                .build();
    }

    @Override
    protected boolean maintainIndexesInTransaction() {
        return true;
    }

    @Test
    void optionsEvolutionTest() throws Exception {
        try (FDBRecordContext context = openContext()) {
            openRecordStore(context, this::addGroupedVectorIndex);

            final RecordMetaData metaData = recordStore.getRecordMetaData();
            final Index index = metaData.getIndex("GroupedVectorIndex");

            // re-specifying every option at its current value is always allowed, and the mutable (stats/concurrency)
            // knobs may take new values
            validateOptionsEvolution(metaData, index,
                    ImmutableMap.<String, String>builder()
                            // immutable — must be re-specified at the same value
                            .put(IndexOptions.VECTOR_ENGINE, VectorIndexEngineKind.GUARDIANN.name())
                            .put(IndexOptions.VECTOR_METRIC, Metric.EUCLIDEAN_METRIC.name())
                            .put(IndexOptions.VECTOR_NUM_DIMENSIONS, "128")
                            .put(IndexOptions.GUARDIANN_PRIMARY_CLUSTER_MAX, "200")
                            .put(IndexOptions.GUARDIANN_PRIMARY_CLUSTER_MIN, "20")
                            .put(IndexOptions.GUARDIANN_MERGE_MAX_EVER_FRACTION, "0.2")
                            .put(IndexOptions.GUARDIANN_MIN_CHILD_FRACTION, "0.1")
                            .put(IndexOptions.GUARDIANN_MAX_RELATIVE_IMBALANCE, "0.36")
                            .put(IndexOptions.GUARDIANN_SPLIT_IMBALANCE_PENALTY, "3.0")
                            .put(IndexOptions.GUARDIANN_DETERMINISTIC_RANDOMNESS, "true")
                            // mutable — stats and concurrency knobs may change freely
                            .put(IndexOptions.VECTOR_SAMPLE_VECTOR_STATS_PROBABILITY, "0.999")
                            .put(IndexOptions.VECTOR_MAINTAIN_STATS_PROBABILITY, "0.78")
                            .put(IndexOptions.VECTOR_STATS_THRESHOLD, "500")
                            .put(IndexOptions.GUARDIANN_SAMPLE_BATCH_SIZE, "25")
                            .put(IndexOptions.GUARDIANN_DELETE_CONCURRENCY, "5")
                            .put(IndexOptions.GUARDIANN_SPLIT_MERGE_CONCURRENCY, "5")
                            .put(IndexOptions.GUARDIANN_REASSIGN_CONCURRENCY, "5")
                            .put(IndexOptions.GUARDIANN_COLLAPSE_CONCURRENCY, "5")
                            .put(IndexOptions.GUARDIANN_BOUNCE_CONCURRENCY, "5")
                            // the storage format of the centroid HNSW can be switched on (and off) for an existing index
                            .put(IndexOptions.GUARDIANN_WRITE_APPENDABLE_CENTROID_NODES, "false").build());

            // switching the engine is never allowed
            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.VECTOR_ENGINE, VectorIndexEngineKind.HNSW.name()));

            // changing an immutable encoding option is not allowed
            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.VECTOR_METRIC, Metric.COSINE_METRIC.name()));

            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.VECTOR_NUM_DIMENSIONS, "768"));

            // changing an immutable cluster-shape knob is not allowed
            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_PRIMARY_CLUSTER_MAX, "500"));

            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_PRIMARY_CLUSTER_MIN, "50"));

            // the merge threshold's other half is equally immutable: the two compose into one trigger, so changing
            // either would re-interpret how aggressively existing clusters are consolidated
            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_MERGE_MAX_EVER_FRACTION, "0.5"));

            // the repartitioning balance gates and the split imbalance weight are immutable for the same reason:
            // they decide how existing data gets reshaped
            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_MIN_CHILD_FRACTION, "0.2"));

            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_MAX_RELATIVE_IMBALANCE, "0.5"));

            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_SPLIT_IMBALANCE_PENALTY, "1.0"));

            // so is the k-means balancing ladder, which decides how evenly an oversized cluster gets split
            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_K_MEANS_BALANCING_LADDER, "0.0,0.05"));

            // changing an immutable construction-time centroid-walk knob is not allowed: an index must be built with a
            // single, fixed set of construction tuning
            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_CONSTRUCTION_CENTROID_EF_RING_SEARCH, "250"));

            assertInvalidOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_CONSTRUCTION_CENTROID_EF_OUTWARD_SEARCH, "800"));

            // a mutable knob may change on its own
            validateOptionsEvolution(metaData, index,
                    optionsWith(IndexOptions.GUARDIANN_SPLIT_MERGE_CONCURRENCY, "7"));
        }
    }

    /**
     * Each k-nearest-neighbor search records, once, the number of clusters it chose to probe: as an occurrence of
     * {@link FDBStoreTimer.SizeEvents#VECTOR_SEARCH_CLUSTERS_PROBED} (and of the number of candidates before pruning,
     * {@link FDBStoreTimer.SizeEvents#VECTOR_SEARCH_CLUSTER_CANDIDATES}), and as one count in the bucket of the
     * {@code VECTOR_SEARCH_CLUSTERS_PROBED_*} histogram that number falls in; and, once per probed cluster, the replica
     * references the scan of that cluster read, as an occurrence of
     * {@link FDBStoreTimer.SizeEvents#VECTOR_SEARCH_CLUSTER_REPLICAS_SCANNED}. Searched once with the default search
     * configuration, which on this index of a handful of clusters probes all of them, and once restricted to a single
     * cluster.
     */
    @ParameterizedTest
    @RandomSeedSource({0x5ca1ab1eL, 0xf00dcafeL})
    void searchRecordsClustersProbed(final long seed) throws Exception {
        final int k = 10;
        final Random random = new Random(seed);
        saveRandomRecords(false, this::addUngroupedVectorIndex, random, 1000);
        final HalfRealVector queryVector = randomHalfVector(random, 128);

        final int probedByDefault = searchAndCheckClustersProbed(queryVector, k, VectorIndexScanOptions.empty());
        assertThat(probedByDefault)
                .as("the 1000 records should have split into several clusters, all within the default budget")
                .isGreaterThan(1);

        final int probedOfOne = searchAndCheckClustersProbed(queryVector, k, VectorIndexScanOptions.builder()
                .putOption(VectorIndexScanOptions.GUARDIANN_SEARCH_MAX_CLUSTERS, 1)
                .putOption(VectorIndexScanOptions.GUARDIANN_SEARCH_MIN_CLUSTERS_BEFORE_PRUNING, 1)
                .build());
        assertThat(probedOfOne).as("clusters probed by a search limited to one cluster").isEqualTo(1);
    }

    /**
     * The buckets of the {@code VECTOR_SEARCH_CLUSTERS_PROBED_*} histogram: the sweep budgets (4, 8, 16 and 48
     * clusters) and the edges between the groups of bucket widths land where they should, every bucket is reachable,
     * and the bucket never moves down as the number of probed clusters grows.
     */
    @Test
    void clustersProbedBuckets() {
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(0))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_2);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(1))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_2);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(2))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_2);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(3))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_4);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(4))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_4);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(8))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_8);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(10))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_10);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(11))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_14);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(16))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_18);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(30))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_30);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(31))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_38);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(48))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_54);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(70))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_70);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(71))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_80);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(120))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_120);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(121))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_128);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(128))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_LE_128);
        assertThat(GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(129))
                .isEqualTo(FDBStoreTimer.Counts.VECTOR_SEARCH_CLUSTERS_PROBED_GT_128);

        final Set<FDBStoreTimer.Counts> reached = new HashSet<>();
        FDBStoreTimer.Counts previous = null;
        for (int numProbed = 0; numProbed <= 200; numProbed++) {
            final FDBStoreTimer.Counts bucket = GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(numProbed);
            if (previous != null) {
                assertThat(bucket.ordinal()).as("bucket of %d clusters", numProbed)
                        .isGreaterThanOrEqualTo(previous.ordinal());
            }
            reached.add(bucket);
            previous = bucket;
        }
        assertThat(reached).as("the buckets reached")
                .containsExactlyInAnyOrderElementsOf(Arrays.stream(FDBStoreTimer.Counts.values())
                        .filter(count -> count.name().startsWith("VECTOR_SEARCH_CLUSTERS_PROBED_"))
                        .collect(Collectors.toList()));
    }

    /**
     * Runs one k-nearest-neighbor search of {@code queryVector} under {@code options}, checks that it recorded its
     * clusters exactly once (one size-event occurrence each, and one count in the right bucket of the histogram), and
     * returns the number of clusters it probed.
     */
    private int searchAndCheckClustersProbed(@Nonnull final HalfRealVector queryVector, final int k,
                                             @Nonnull final VectorIndexScanOptions options) throws Exception {
        final RecordQueryIndexPlan plan = new RecordQueryIndexPlan("UngroupedVectorIndex", field("recNo"),
                createVectorIndexScanComparisons(queryVector, k, options), IndexFetchMethod.SCAN_AND_FETCH,
                RecordQueryFetchFromPartialRecordPlan.FetchIndexRecords.PRIMARY_KEY, false, false, Optional.empty(),
                Type.Record.fromFieldDescriptorsMap(Type.Record.toFieldDescriptorMap(
                        VectorRecord.getDescriptor().getFields())),
                QueryPlanConstraint.noConstraint());
        try (FDBRecordContext context = openContext()) {
            openRecordStore(context, this::addUngroupedVectorIndex);
            timer.reset();
            int results = 0;
            try (RecordCursorIterator<FDBQueriedRecord<Message>> cursor = executeQuery(plan)) {
                while (cursor.hasNext()) {
                    Objects.requireNonNull(cursor.next());
                    results++;
                }
            }
            assertThat(results).as("results").isEqualTo(k);

            final StoreTimer.Counter probed = timer.getCounter(FDBStoreTimer.SizeEvents.VECTOR_SEARCH_CLUSTERS_PROBED);
            final StoreTimer.Counter candidates =
                    timer.getCounter(FDBStoreTimer.SizeEvents.VECTOR_SEARCH_CLUSTER_CANDIDATES);
            assertThat(probed).as("the probed-clusters size event").isNotNull();
            assertThat(candidates).as("the candidate-clusters size event").isNotNull();
            assertThat(probed.getCount()).as("searches recording their probed clusters").isEqualTo(1);
            assertThat(candidates.getCount()).as("searches recording their candidate clusters").isEqualTo(1);
            final int numProbed = Math.toIntExact(probed.getCumulativeValue());
            assertThat(numProbed).as("clusters probed")
                    .isBetween(1, Math.toIntExact(candidates.getCumulativeValue()));

            // One occurrence per probed cluster, of the replica references its scan read, which are among the
            // references the search read.
            final StoreTimer.Counter replicas =
                    timer.getCounter(FDBStoreTimer.SizeEvents.VECTOR_SEARCH_CLUSTER_REPLICAS_SCANNED);
            assertThat(replicas).as("the replicas-per-probed-cluster size event").isNotNull();
            assertThat(replicas.getCount()).as("probed clusters recording their replicas").isEqualTo(numProbed);
            assertThat(replicas.getCumulativeValue()).as("replica references read")
                    .isBetween(0L, (long)timer.getCount(FDBStoreTimer.Counts.VECTOR_VECTOR_READS));

            final FDBStoreTimer.Counts bucket = GuardiannVectorIndexEngine.OnRead.clustersProbedBucket(numProbed);
            for (final FDBStoreTimer.Counts count : FDBStoreTimer.Counts.values()) {
                if (count.name().startsWith("VECTOR_SEARCH_CLUSTERS_PROBED_")) {
                    assertThat(timer.getCount(count)).as("searches counted in %s", count)
                            .isEqualTo(count == bucket ? 1 : 0);
                }
            }
            return numProbed;
        }
    }

    /**
     * The engine's standard {@link #indexOptions()} with a single option overridden (or added). Used to build the
     * "changed exactly one option" cases; unlike an {@link ImmutableMap.Builder}, this overwrites an existing key rather
     * than rejecting the duplicate.
     *
     * @param key the option to override
     * @param value the new value
     * @return the options with {@code key} set to {@code value}
     */
    @Nonnull
    private Map<String, String> optionsWith(@Nonnull final String key, @Nonnull final String value) {
        final Map<String, String> merged = new HashMap<>(indexOptions());
        merged.put(key, value);
        return ImmutableMap.copyOf(merged);
    }
}
