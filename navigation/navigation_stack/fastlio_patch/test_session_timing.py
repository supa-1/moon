"""Compile the actual dependency-free session/timer helpers, verify payloads.

This does not substitute for building the full ROS/PCL FAST-LIO node on target.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


def actual_block(source, prefix):
    start = source.index(prefix)
    first = source.index('{', start)
    depth = 1
    at = first + 1
    while depth:
        depth += (source[at] == '{') - (source[at] == '}')
        at += 1
    return source[start:at]


class PayloadTests(unittest.TestCase):
    def test_payload_hashes_and_prior_source_upgrade_support(self):
        manifest = json.loads((ROOT / 'manifest.json').read_text())
        for entry in manifest['files']:
            self.assertEqual(hashlib.sha256((ROOT / entry['payload']).read_bytes()).hexdigest(),
                             entry['patched_sha256'], entry['path'])
        accepted = manifest['files'][0]['accepted_sha256']
        for prior in ('63fc4d567e3952d4c7a5d08a9d3b15ded6ceb919ae75f463abf25c851c1af1f9',
                      '4e2a1c11c8067f342fb0d5ecaee3fc6c98cd5a1ad06d11d8689b87fea78d28e4',
                      '12955a08100388ef0f003f7cf961364265168f0ef1379132a961e560da3c83b2'):
            self.assertIn(prior, accepted)

    def test_actual_session_identity_and_scope_timer_normal_early_exception_paths(self):
        compiler = shutil.which('g++') or shutil.which('clang++')
        if not compiler:
            self.skipTest('No C++ compiler; full ROS target build still required')
        source = (ROOT / 'source/src/laserMapping.cpp').read_text()
        session = actual_block(source, '    static const string& process_session_id()')
        timer = actual_block(source, 'struct ScopedWallDuration') + ';'
        program = r'''
#include <random>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <unistd.h>
#include <string>
#include <iostream>
#include <cmath>
#include <cstdint>
using std::string;
double wall_now = 0.0;
double omp_get_wtime() { return wall_now; }
''' + timer + '\n' + session + r'''
int main() {
    double elapsed = -1.0;
    { ScopedWallDuration scope(elapsed); wall_now = 0.25; }
    if (std::abs(elapsed - 0.25) > 1e-10) return 1;
    auto early = [&]() { ScopedWallDuration scope(elapsed); wall_now = 0.75; return; };
    early();
    if (std::abs(elapsed - 0.5) > 1e-10) return 2;
    try { ScopedWallDuration scope(elapsed); wall_now = 1.5; throw 7; } catch (int) {}
    if (std::abs(elapsed - 0.75) > 1e-10) return 3;
    const string first = process_session_id();
    if (first != process_session_id()) return 4;
    std::cout << first << std::endl;
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / 'actual_session_timing.cpp'
            exe = Path(directory) / 'actual_session_timing.exe'
            cpp.write_text(program)
            subprocess.run([compiler, '-std=c++14', str(cpp), '-o', str(exe)], check=True,
                           capture_output=True, text=True, timeout=60)
            outputs = [subprocess.run([str(exe)], check=True, capture_output=True,
                                      text=True, timeout=10).stdout.strip() for _ in range(2)]
            for identity in outputs:
                self.assertRegex(identity, r'^fastlio-[0-9a-f]{32}-[0-9a-f]+-[0-9a-f]+$')
            self.assertNotEqual(*outputs)


if __name__ == '__main__':
    unittest.main()
