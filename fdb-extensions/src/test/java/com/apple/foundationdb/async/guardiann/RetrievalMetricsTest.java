/*
 * RetrievalMetricsTest.java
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

import org.junit.jupiter.api.Test;

import javax.annotation.Nonnull;
import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

/**
 * Unit tests for {@link RetrievalMetrics}: its means, nearest-rank percentiles and minimums over the queries that had
 * ground truth.
 */
class RetrievalMetricsTest {
    /** Five queries with recalls 0.2 to 1.0 (id-based recalls half that), listed out of order, and one undefined. */
    private static final RetrievalMetrics METRICS = RetrievalMetrics.of(List.of(
            metrics(0.6d), metrics(1.0d), QueryRetrievalMetrics.UNDEFINED, metrics(0.2d), metrics(0.8d),
            metrics(0.4d)));

    @Test
    void meansSkipQueriesWithoutGroundTruth() {
        assertThat(METRICS.countedQueries()).isEqualTo(5);
        assertThat(METRICS.meanRecall()).isEqualTo(0.6d, within(1.0e-12));
        assertThat(METRICS.meanIdRecall()).isEqualTo(0.3d, within(1.0e-12));
    }

    @Test
    void percentileIsTheNearestRank() {
        // Sorted: 0.2, 0.4, 0.6, 0.8, 1.0; the index is max(0, ceil(fraction * 5) - 1).
        assertThat(METRICS.percentile(QueryRetrievalMetrics::recall, 0.0d)).isEqualTo(0.2d);
        assertThat(METRICS.percentile(QueryRetrievalMetrics::recall, 0.05d)).isEqualTo(0.2d);
        assertThat(METRICS.percentile(QueryRetrievalMetrics::recall, 0.21d)).isEqualTo(0.4d);
        assertThat(METRICS.percentile(QueryRetrievalMetrics::recall, 0.5d)).isEqualTo(0.6d);
        assertThat(METRICS.percentile(QueryRetrievalMetrics::recall, 1.0d)).isEqualTo(1.0d);
        assertThat(METRICS.percentile(QueryRetrievalMetrics::idRecall, 0.5d)).isEqualTo(0.3d);
    }

    @Test
    void minIsTheWorstQuery() {
        assertThat(METRICS.min(QueryRetrievalMetrics::recall)).isEqualTo(0.2d);
        assertThat(METRICS.min(QueryRetrievalMetrics::idRecall)).isEqualTo(0.1d);
    }

    @Test
    void withoutGroundTruthEverythingIsNaN() {
        final RetrievalMetrics none = RetrievalMetrics.of(List.of(QueryRetrievalMetrics.UNDEFINED));

        assertThat(none.countedQueries()).isZero();
        assertThat(none.meanIdRecall()).isNaN();
        assertThat(none.percentile(QueryRetrievalMetrics::recall, 0.05d)).isNaN();
        assertThat(none.min(QueryRetrievalMetrics::recall)).isNaN();
    }

    @Test
    void percentileFractionMustBeInTheUnitInterval() {
        assertThatThrownBy(() -> METRICS.percentile(QueryRetrievalMetrics::recall, 1.5d))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> METRICS.percentile(QueryRetrievalMetrics::recall, -0.1d))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Nonnull
    private static QueryRetrievalMetrics metrics(final double recall) {
        return new QueryRetrievalMetrics(recall, recall / 2.0d, recall, recall);
    }
}
