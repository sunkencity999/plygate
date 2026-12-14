# Nastran output samples

Excerpts (the shell element force pages only) of two output files from the
test models of pyNastran, https://github.com/SteveDoyle2/pyNastran
(BSD 3-clause license, Copyright (c) 2011-2024 Steven Doyle and contributors):

| File here | From |
|---|---|
| `static_solid_shell_bar_forces.f06` | `models/sol_101_elements/static_solid_shell_bar.f06`, lines 409-461 |
| `static_solid_shell_bar_stress_e6.txt` | the same file, lines 819-826 (stress in element 6, used to check the sign of the moments) |
| `flat_plate_composite_forces.f06` | `pyNastran/op2/test/examples/coord_transform/test_flat_plate_composite/flat_plate_composite.f06`, lines 345-533 |

They are here so the F06 reader is tested against files a real solver wrote.

## Bulk data samples

Excerpts (composite properties, their materials and a few elements) of input
files from the same repository, written by Femap, NX, Patran and by hand:

| File here | From |
|---|---|
| `flat_plate_composite_props.bdf` | `pyNastran/op2/test/examples/coord_transform/test_flat_plate_composite/flat_plate_composite.bdf`, lines 1-16, 107-124 and 193-196 |
| `nx_pcompg_fused_fields.bdf` | `models/nx/laminate/laminate_elstrn_fiber_center.bdf`, lines 122-142 |
| `patran_sandwich_pcomp.bdf` | `models/msc/failure_indices_strength_ratio/TestStressTemp.bdf`, lines 52-82 |
| `msc_named_continuations.bdf` | `models/other/v10112.bdf`, lines 36-50 |
| `pcomp_and_pcompg.bdf` | `models/other/pmultrand.bdf`, lines 25-34 |

They are here so the PCOMP/PCOMPG/MAT8 reader is tested against decks that real
pre-processors wrote: fixed fields with no spaces between them, named and
unnamed continuation lines, exponents without an E, and a sandwich laminate.
