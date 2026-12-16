#!/bin/bash
set -ex

# Argument List
args=" "

# Check for MPI
if [[ $MPI == 'y' ]]; then
  args="${args} --mpi "
fi

# Check for event-based
if [[ $EVENT == 'y' ]]; then
  args="${args} --event "
fi

# DEBUG: find why cpp_driver fails after PR 5's unit tests
set +e
echo "=== cpp_driver alone ==="
pytest -v -x --tb=long -rA tests/regression_tests/cpp_driver
echo "=== PR 5 unit tests then cpp_driver ==="
pytest -v -x --tb=long tests/unit_tests/test_filter_expansion.py tests/unit_tests/test_tally_arithmetic_types.py tests/unit_tests/test_tally_derivative.py tests/unit_tests/test_data_distributions.py tests/unit_tests/test_trigger.py tests/unit_tests/test_mixin.py tests/regression_tests/cpp_driver
echo "=== all unit tests then cpp_driver ==="
pytest -v -x --tb=long tests/unit_tests tests/regression_tests/cpp_driver
exit 1
