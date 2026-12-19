from conan import ConanFile
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


class KarstosCoreConan(ConanFile):
    name = "karstos-core"
    version = "0.1.0"
    license = "Proprietary"
    description = "Karstos warehouse mapping core: multi-camera SfM, Manhattan constraints, digital twin export"
    settings = "os", "arch", "compiler", "build_type"
    options = {"shared": [True, False], "fPIC": [True, False], "with_tests": [True, False]}
    default_options = {
        "shared": False,
        "fPIC": True,
        "with_tests": True,
        # Keep OpenCV small: we only need core, imgproc, imgcodecs, features2d, flann, calib3d.
        # If Conan reports an unknown option for your recipe revision, delete that line.
        "opencv/*:dnn": False,
        "opencv/*:gapi": False,
        "opencv/*:ml": False,
        "opencv/*:objdetect": False,
        "opencv/*:photo": False,
        "opencv/*:stitching": False,
        "opencv/*:video": False,
        "opencv/*:with_ffmpeg": False,
    }
    exports_sources = "CMakeLists.txt", "include/*", "src/*", "apps/*", "tests/*"

    def config_options(self):
        if self.settings.os == "Windows":
            del self.options.fPIC

    def requirements(self):
        self.requires("eigen/3.4.0", transitive_headers=True)
        self.requires("opencv/4.10.0", transitive_headers=True)
        self.requires("ceres-solver/2.2.0")
        self.requires("cpp-httplib/0.46.1", visible=False)  # karstos_live only (header-only)

    def layout(self):
        cmake_layout(self)

    def generate(self):
        CMakeDeps(self).generate()
        tc = CMakeToolchain(self)
        tc.variables["KARSTOS_BUILD_TESTS"] = bool(self.options.with_tests)
        tc.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        if self.options.with_tests:
            cmake.test()

    def package(self):
        CMake(self).install()

    def package_info(self):
        self.cpp_info.libs = ["karstos_core"]
        self.cpp_info.set_property("cmake_file_name", "karstos-core")
        self.cpp_info.set_property("cmake_target_name", "karstos::core")
