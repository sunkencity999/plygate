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
