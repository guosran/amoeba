//===- OrbitTestBase.h - Pure C++17 shared test helpers (no MLIR deps) ----===//
#ifndef AMOEBA_TEST_ORBIT_COMMON_TEST_BASE_H
#define AMOEBA_TEST_ORBIT_COMMON_TEST_BASE_H

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace orbit_test {

inline int &checkCounter() {
  static int count = 0;
  return count;
}

inline void check(bool cond, const char *msg, int line = 0) {
  if (!cond) {
    std::cerr << "FAIL";
    if (line > 0) {
      std::cerr << " (line " << line << ")";
    }
    std::cerr << ": " << msg << "\n";
    std::exit(1);
  }
  ++checkCounter();
}

inline void check(bool cond, const std::string &msg, int line = 0) {
  check(cond, msg.c_str(), line);
}

inline bool nearEqual(double actual, double expected, double tol = 1e-12) {
  return std::isfinite(actual) && std::fabs(actual - expected) <= tol;
}

inline bool expectExactError(bool succeeded, const std::string &actualError,
                             const std::string &expectedError,
                             std::string &reportError) {
  if (succeeded) {
    reportError = "expected failure '" + expectedError + "' but succeeded";
    return false;
  }
  if (actualError != expectedError) {
    reportError = "expected error '" + expectedError + "' but got '" +
                  actualError + "'";
    return false;
  }
  return true;
}

inline int finishTest(const char *suiteName) {
  std::cout << "PASS: " << suiteName << " (" << checkCounter() << " checks)\n";
  return 0;
}

} // namespace orbit_test

#define ORBIT_CHECK(...)                                                       \
  ::orbit_test::check(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __LINE__)

#define ORBIT_CHECK_MSG(cond, msg)                                             \
  ::orbit_test::check(static_cast<bool>(cond), (msg), __LINE__)

#define ORBIT_CHECK_ERR(cond, err)                                             \
  ::orbit_test::check(static_cast<bool>(cond),                                 \
                      std::string(#cond) + " (" + (err) + ")", __LINE__)

#endif // AMOEBA_TEST_ORBIT_COMMON_TEST_BASE_H
