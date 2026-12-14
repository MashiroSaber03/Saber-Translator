//! Print-only Windows components must not be load-time imports of `photocraft.exe`: stripped
//! Windows images (NTLite, some N/LTSC builds) lack them, and a load-time import stops the app
//! from starting at all (#5884 Windows.Data.Pdf.dll, #8272 prntvpt.dll). `build.rs` delay-loads
//! them, and winprint looks up the PDF renderer only when a job first prints, so the exe may not
//! name Windows.Data.Pdf.dll at all; this reads the built exe's PE import tables to prove it.
#![cfg(all(target_os = "windows", target_env = "msvc", target_pointer_width = "64",))]

/// Loaded on first use by the print commands, which check them first.
const PRINT_ONLY: [&str; 2] = ["windows.data.pdf.dll", "prntvpt.dll"];
/// The print-only DLLs the exe links to: the Print Ticket API's functions are linked, so they must be delay-loaded.
const DELAY_LOADED: [&str; 1] = ["prntvpt.dll"];

/// The built exe never names a print-only DLL in its import table; the ones it links name it in its delay-load table.
#[test]
fn print_only_system_dlls_are_delay_loaded() {
    // The run-time variable first: a run from a nextest archive points it at the extracted exe,
    // while the compile-time path names the directory the archive was built in.
    let path = std::env::var("CARGO_BIN_EXE_photocraft").unwrap_or_else(|_| env!("CARGO_BIN_EXE_photocraft").to_string());
    let exe = std::fs::read(path).unwrap();
    let pe = Pe::parse(&exe);
    let imports = pe.dll_names(1, 20, 12);
    let delayed = pe.dll_names(13, 32, 4);
    assert!(imports.iter().any(|d| d == "kernel32.dll"), "the import table parses: {imports:?}");
    for dll in PRINT_ONLY {
        assert!(!imports.iter().any(|d| d == dll), "{dll} is a load-time import: {imports:?}");
    }
    for dll in DELAY_LOADED {
        assert!(delayed.iter().any(|d| d == dll), "{dll} is not delay-loaded: {delayed:?}");
    }
}

/// Just enough of a PE32+ image to list the DLLs its import directories name.
struct Pe<'a> {
    bytes: &'a [u8],
    /// Virtual address, virtual size, file offset of each section.
    sections: Vec<(u32, u32, u32)>,
    /// Offset of the optional header's data directories.
    directories: usize,
}

impl<'a> Pe<'a> {
    /// Reads the PE headers and section table of a PE32+ image, panicking (a test) on any other.
    fn parse(bytes: &'a [u8]) -> Self {
        let pe = u32_at(bytes, 0x3c) as usize;
        assert_eq!(&bytes[pe..pe + 4], b"PE\0\0");
        let coff = pe + 4;
        let sections = u16_at(bytes, coff + 2) as usize;
        let optional = coff + 20;
        let optional_size = u16_at(bytes, coff + 16) as usize;
        assert_eq!(u16_at(bytes, optional), 0x20b, "a PE32+ image");
        let table = optional + optional_size;
        let sections = (0..sections)
            .map(|i| {
                let s = table + i * 40;
                (u32_at(bytes, s + 12), u32_at(bytes, s + 8), u32_at(bytes, s + 20))
            })
            .collect();
        Pe { bytes, sections, directories: optional + 112 }
    }

    /// The file offset of relative virtual address `rva`, through the section that holds it.
    fn offset(&self, rva: u32) -> usize {
        let &(va, _, raw) = self.sections.iter().find(|&&(va, size, _)| rva >= va && rva < va + size).unwrap();
        (rva - va + raw) as usize
    }

    /// The DLL names of data directory `index`: an array of `entry`-byte descriptors, ended by an
    /// all-zero one, with the name's RVA at `name_at`.
    fn dll_names(&self, index: usize, entry: usize, name_at: usize) -> Vec<String> {
        let rva = u32_at(self.bytes, self.directories + index * 8);
        if rva == 0 {
            return Vec::new();
        }
        let start = self.offset(rva);
        (0..)
            .map(|i| start + i * entry)
            .take_while(|&d| self.bytes[d..d + entry].iter().any(|&b| b != 0))
            .map(|d| {
                let name = self.offset(u32_at(self.bytes, d + name_at));
                let end = name + self.bytes[name..].iter().position(|&b| b == 0).unwrap();
                String::from_utf8_lossy(&self.bytes[name..end]).to_ascii_lowercase()
            })
            .collect()
    }
}

/// The little-endian `u16` at byte offset `at`.
fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

/// The little-endian `u32` at byte offset `at`.
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
