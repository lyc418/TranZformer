const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const cuda_path = b.option([]const u8, "cuda-path", "Path to CUDA toolkit") orelse "/usr/local/cuda";
    const enable_cuda = b.option(bool, "cuda", "Enable CUDA support") orelse true;

    const exe = b.addExecutable(.{
        .name = "tranzformer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });

    if (enable_cuda) {
        const cuda_lib_path = b.fmt("{s}/lib64", .{cuda_path});
        const cuda_include_path = b.fmt("{s}/include", .{cuda_path});

        exe.root_module.addLibraryPath(.{ .cwd_relative = cuda_lib_path });
        exe.root_module.addLibraryPath(.{ .cwd_relative = "/usr/lib/wsl/lib" });
        exe.root_module.addIncludePath(.{ .cwd_relative = cuda_include_path });
        exe.root_module.linkSystemLibrary("cuda", .{});
        exe.root_module.linkSystemLibrary("cudart", .{});
    }

    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }

    const run_step = b.step("run", "Run tranzformer");
    run_step.dependOn(&run_cmd.step);

    const unit_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });

    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_unit_tests.step);
}
