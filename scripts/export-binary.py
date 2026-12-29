"""Rebuild the equal-mass npgs showcase orbit from a local NPGS checkout."""
from pathlib import Path
import subprocess, sys, tempfile

source = Path(sys.argv[1]) / 'NPGS/Sources/Program/ConicOrbit.h'
out = Path(__file__).resolve().parents[1] / 'public/binary-orbit.bin'
with tempfile.TemporaryDirectory() as tmp:
    # The exporter calls Extend synchronously. No engine job queue is needed.
    orbit = source.read_text().replace('#pragma once', '').replace('#include "Engine/Core/Runtime/Threads/ThreadPool.h"', '''
#include <cstdint>
#include <numbers>
#include <cstdio>
namespace Runtime::Thread {
struct FThreadPool {
    static FThreadPool* GetInstance() { static FThreadPool pool; return &pool; }
    template <typename T> void Submit(T work) { work(); }
};
}''')
    cpp = Path(tmp) / 'orbit.cpp'
    cpp.write_text(orbit + r"""
int main() {
    using namespace Npgs::World::Binary::Conic;
    auto orbit = Get(0.5, {0,0.075,0}, {0,0.075,0}, 0, 8, 0, 0, true).second;
    constexpr int start = -4096;
    orbit->Extend(start, false);
    orbit->Extend(4096, true);
    if (!orbit->PlanarSymmetry || !std::isfinite(orbit->MergerEnd)) return 1;
    double mass = 1.0 + 0.25 * orbit->FinalEnergy;
    double spin = std::clamp(orbit->FinalAngular.y / mass, -0.998 * mass, 0.998 * mass);
    auto write = [](double x, double z, double vx, double vz) {
        float row[] = {float(x), float(z), float(vx), float(vz)};
        std::fwrite(row, sizeof(row), 1, stdout);
    };
    write(start, orbit->MergerEnd, mass, spin);
    for (int t = start; t <= std::ceil(orbit->MergerEnd); ++t) {
        auto s = orbit->Evaluate(t);
        write(s.Position[0], s.Position[2], s.Velocity[0], s.Velocity[2]);
    }
}
""")
    exe = Path(tmp) / 'orbit'
    subprocess.run(['c++', '-std=c++20', '-O2', str(cpp), '-o', str(exe)], check=True)
    out.write_bytes(subprocess.check_output([str(exe)]))
