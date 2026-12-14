// Copyright (c) 2026, Apple Inc. All rights reserved.
//
// Use of this source code is governed by a BSD-3-clause license that can be
// found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause

#include "MLModelTests.hpp"
#include "../src/Format.hpp"
#include "../src/Model.hpp"

#include "framework/TestUtils.hpp"

using namespace CoreML;

namespace {
    void addArrayFeature(Specification::FeatureDescription* feature, const std::string& name,
                         const std::vector<int64_t>& shape) {
        feature->set_name(name);
        auto* arrayType = feature->mutable_type()->mutable_multiarraytype();
        arrayType->set_datatype(Specification::ArrayFeatureType_ArrayDataType_FLOAT32);
        for (auto dim : shape) {
            arrayType->add_shape(dim);
        }
    }

    // A valid NMS model whose outputs carry no shape information.
    Specification::Model makeNMSModel() {
        Specification::Model m;
        m.set_specificationversion(MLMODEL_SPECIFICATION_VERSION);
        auto* description = m.mutable_description();
        addArrayFeature(description->add_input(), "confidence_in", {10, 3});
        addArrayFeature(description->add_input(), "coordinates_in", {10, 4});
        addArrayFeature(description->add_output(), "confidence_out", {});
        addArrayFeature(description->add_output(), "coordinates_out", {});

        auto* nms = m.mutable_nonmaximumsuppression();
        nms->set_confidenceinputfeaturename("confidence_in");
        nms->set_coordinatesinputfeaturename("coordinates_in");
        nms->set_confidenceoutputfeaturename("confidence_out");
        nms->set_coordinatesoutputfeaturename("coordinates_out");
        nms->set_iouthreshold(0.5);
        nms->set_confidencethreshold(0.1);
        nms->mutable_picktop()->set_perclass(false);
        return m;
    }

    void setShapeRange(Specification::FeatureDescription* feature,
                       const std::vector<std::pair<uint64_t, int64_t>>& ranges) {
        auto* shapeRange = feature->mutable_type()->mutable_multiarraytype()->mutable_shaperange();
        for (const auto& r : ranges) {
            auto* sizeRange = shapeRange->add_sizeranges();
            sizeRange->set_lowerbound(r.first);
            sizeRange->set_upperbound(r.second);
        }
    }
}

int testNMSValidatorCoordinatesOutputShapeRank() {
    auto m = makeNMSModel();
    ML_ASSERT_GOOD(Model::validate(m));

    // confidence output is 2-D, coordinates output is 3-D: must be rejected.
    addArrayFeature(m.mutable_description()->mutable_output(0), "confidence_out", {10, 3});
    addArrayFeature(m.mutable_description()->mutable_output(1), "coordinates_out", {10, 4, 1});
    ML_ASSERT_BAD(Model::validate(m));
    return 0;
}

int testNMSValidatorShapeRangeDim0Mismatch() {
    auto m = makeNMSModel();
    setShapeRange(m.mutable_description()->mutable_output(0), {{0, 10}, {3, 3}});
    setShapeRange(m.mutable_description()->mutable_output(1), {{0, 10}, {4, 4}});
    ML_ASSERT_GOOD(Model::validate(m));

    // Dimension 0 (number of boxes) differs between confidence and coordinates.
    m.mutable_description()->mutable_output(1)->mutable_type()->mutable_multiarraytype()
        ->mutable_shaperange()->mutable_sizeranges(0)->set_upperbound(20);
    ML_ASSERT_BAD(Model::validate(m));
    return 0;
}
