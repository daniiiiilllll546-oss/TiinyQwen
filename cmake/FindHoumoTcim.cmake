include(FindPackageHandleStandardArgs)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
set(_houmo_root "/data/houmo-drv-xh2_v1.4.1")
if(NOT "$ENV{HOUMO_SDK_PATH}" STREQUAL "${_houmo_root}")
  message(FATAL_ERROR "Export HOUMO_SDK_PATH=${_houmo_root} (without /hal/lib)")
endif()
if("$ENV{TCIM_RUNTIME_PATH}" STREQUAL "")
  message(FATAL_ERROR "TCIM_RUNTIME_PATH must point to the TCIM runtime root")
endif()
find_path(HoumoTcim_INCLUDE_DIR NAMES tcim/tcim_runtime.h tcim_runtime.h
          PATHS "$ENV{TCIM_RUNTIME_PATH}/include" NO_DEFAULT_PATH)
find_library(HoumoTcim_RUNTIME NAMES tcim_runtime PATHS "$ENV{TCIM_RUNTIME_PATH}/lib" NO_DEFAULT_PATH)
find_library(HoumoTcim_HAL NAMES hal_xh2a PATHS "${_houmo_root}/hal/lib" NO_DEFAULT_PATH)
if(HoumoTcim_INCLUDE_DIR AND HoumoTcim_RUNTIME AND HoumoTcim_HAL)
  # Compile each real call with its parameter and return types, including
  # LoadModelInfo, SetDummyTensors, GetSubBuffer, SetDevInput/Output and reset
  # callback registration. This also resolves overloaded methods and links
  # against the selected pair of libraries. Invalidate the check on SDK updates.
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_DEFINITIONS -DTIINY_HAVE_HOUMO=1)
  set(CMAKE_REQUIRED_FLAGS "-std=c++20 -fno-rtti")
  set(CMAKE_REQUIRED_INCLUDES "${HoumoTcim_INCLUDE_DIR}" "${PROJECT_SOURCE_DIR}/include")
  set(CMAKE_REQUIRED_LIBRARIES "${HoumoTcim_RUNTIME}" "${HoumoTcim_HAL}"
      nlohmann_json::nlohmann_json Threads::Threads ${CMAKE_DL_LIBS})
  unset(HoumoTcim_ABI_OK CACHE)
  check_cxx_source_compiles("
    #include \"${PROJECT_SOURCE_DIR}/src/core/topology.cpp\"
    #include \"${PROJECT_SOURCE_DIR}/src/backend/xh2_hal_backend.cpp\"
    int main() { return tiinyqwen::create_xh2_hal_backend() ? 0 : 1; }
  " HoumoTcim_ABI_OK)
  cmake_pop_check_state()
endif()
find_package_handle_standard_args(HoumoTcim REQUIRED_VARS HoumoTcim_INCLUDE_DIR
  HoumoTcim_RUNTIME HoumoTcim_HAL HoumoTcim_ABI_OK
  REASON_FAILURE_MESSAGE "Check XH2 v1.4.1 installation and the overload diagnostics in CMakeFiles")
if(HoumoTcim_FOUND AND NOT TARGET HoumoTcim::Runtime)
  add_library(HoumoTcim::Runtime INTERFACE IMPORTED)
  target_include_directories(HoumoTcim::Runtime SYSTEM INTERFACE "${HoumoTcim_INCLUDE_DIR}")
  target_compile_definitions(HoumoTcim::Runtime INTERFACE TIINY_HAVE_HOUMO=1)
  target_link_libraries(HoumoTcim::Runtime INTERFACE "${HoumoTcim_RUNTIME}" "${HoumoTcim_HAL}")
endif()
