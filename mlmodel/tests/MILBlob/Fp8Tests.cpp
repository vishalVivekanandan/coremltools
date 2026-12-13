// Copyright (c) 2026, Apple Inc. All rights reserved.
//
// Use of this source code is governed by a BSD-3-clause license that can be
// found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause

#include "MILBlob/Fp8.hpp"
#include "framework/TestUtils.hpp"
#include "MLModelTests.hpp"

#include <stdexcept>

using namespace MILBlob;

int testFp8E4M3FNFromFloatOverflow()
{
    // 448 is the largest finite Fp8E4M3FN value.
    auto maxFinite = Fp8E4M3FN::FromFloat(448.f);
    ML_ASSERT_NOT(maxFinite.IsNaN());
    ML_ASSERT_EQ(maxFinite.GetFloat(), 448.f);
    ML_ASSERT_EQ(Fp8E4M3FN::FromFloat(-448.f).GetFloat(), -448.f);

    // 480 would need the NaN bit pattern (S.1111.111); it must overflow, not become NaN.
    ML_ASSERT_THROWS(Fp8E4M3FN::FromFloat(480.f), std::range_error);
    ML_ASSERT_THROWS(Fp8E4M3FN::FromFloat(-480.f), std::range_error);
    ML_ASSERT_THROWS(Fp8E4M3FN::FromFloat(512.f), std::range_error);
    return 0;
}
