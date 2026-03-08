filepath = "/Users/williamroux/Documents/Projets/Taxi-Driver/src/multi_passenger/core/environment.py"
with open(filepath, "r") as f:
    lines = f.readlines()

in_ansi = False
for i, line in enumerate(lines):
    if line.startswith("    def _render_ansi(self):"):
        in_ansi = True
        continue
    if in_ansi:
        if line.startswith("            "):
            lines[i] = line[4:]
        if line.strip() == "return out_str":
            in_ansi = False

with open(filepath, "w") as f:
    f.writelines(lines)
