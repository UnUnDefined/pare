"""Negative controls on the final ELF. None of the mutated bytes are executed."""

import os
from pathlib import Path
from unittest import TestCase, main

import kernel

EXE = Path(os.environ.get("BRIDGE_ELF", "target/release/examples/bench"))


class KernelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = EXE.read_bytes()
        cls.found = kernel.extract(cls.data)
        cls.found.check()

    def test_one_bit_per_byte(self):
        for i in range(kernel.SIZE):
            with self.subTest(index=i):
                changed = bytearray(self.data)
                changed[self.found.offset + i] ^= 1
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    kernel.extract(changed).check()

    def test_no_symbol_even_if_bytes_exist(self):
        changed = self.data.replace(kernel.NAME, b"_" * len(kernel.NAME))
        self.assertIn(self.found.code, changed)
        with self.assertRaisesRegex(ValueError, "one kernel"):
            kernel.extract(changed)

    def test_wrong_machine(self):
        changed = bytearray(self.data)
        changed[18] = 183  # EM_AARCH64
        with self.assertRaises(ValueError):
            kernel.extract(changed)

    def test_truncated(self):
        for size in [0, 63, self.found.offset, len(self.data) - 1]:
            with self.assertRaises(ValueError):
                kernel.extract(self.data[:size])

    def test_text_relocations(self):
        header = kernel.HEADER.unpack_from(self.data)
        for i in range(header[10]):
            offset = header[5] + i * header[9]
            kind, _, file_offset, *_ = kernel.PROGRAM.unpack_from(self.data, offset)
            if kind == 2:
                for tag, value in [(22, 0), (30, 4)]:
                    changed = bytearray(self.data)
                    kernel.DYNAMIC.pack_into(changed, file_offset, tag, value)
                    with self.assertRaisesRegex(ValueError, "text relocations"):
                        kernel.extract(changed)
                return
        self.skipTest("no dynamic segment")

    def test_non_executable_or_writable_mapping(self):
        header = kernel.HEADER.unpack_from(self.data)
        for i in range(header[10]):
            offset = header[5] + i * header[9]
            kind, flags, *_ = kernel.PROGRAM.unpack_from(self.data, offset)
            if kind == 1 and flags == 5:
                for bad_flags in [4, 7]:
                    changed = bytearray(self.data)
                    changed[offset + 4] = bad_flags
                    with self.assertRaises(ValueError):
                        kernel.extract(changed)
                return
        self.fail("no executable segment")


if __name__ == "__main__":
    main()
