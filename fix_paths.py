
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
BACKUP = ROOT / "_backup_scripts"

# =====================================================
# 1. FILE MAPPING
# =====================================================

file_mapping = {
    # Raw data
    "Raw_2024.csv": "data/raw/Raw_2024.csv",
    "Raw_2025.csv": "data/raw/Raw_2025.csv",
    "Raw_2026.csv": "data/raw/Raw_2026.csv",
    "Raw_Q3_2026_Canada.csv": "data/raw/Raw_Q3_2026_Canada.csv",
    "gdp_canada_2025.csv": "data/raw/gdp_canada_2025.csv",
    "2024_SML.csv": "data/raw/2024_SML.csv",

    # Processed data
    "Combined_2024_2026.csv": "data/processed/Combined_2024_2026.csv",
    "clean_ai_adoption.csv": "data/processed/clean_ai_adoption.csv",
    "us_tech_dependency_by_naics.csv": "data/processed/us_tech_dependency_by_naics.csv",

    # Output tables
    "canada_2027_predictions.csv": "outputs/tables/canada_2027_predictions.csv",
    "canada_2027_market_sizing.csv": "outputs/tables/canada_2027_market_sizing.csv",
    "canada_2027_strategy_with_us_dep.csv": "outputs/tables/canada_2027_strategy_with_us_dep.csv",
    "canada_2027_q3_validation.csv": "outputs/tables/canada_2027_q3_validation.csv",
    "industry_2027_confidence_intervals.csv": "outputs/tables/industry_2027_confidence_intervals.csv",

    # Output figures
    "eda_histogram.png": "outputs/figures/eda_histogram.png",
    "eda_boxplot_year.png": "outputs/figures/eda_boxplot_year.png",
    "quebec_strategic_matrix.png": "outputs/figures/quebec_strategic_matrix.png",
    "chart1_distribution_histogram.png": "outputs/figures/chart1_distribution_histogram.png",
    "chart2_adoption_by_year.png": "outputs/figures/chart2_adoption_by_year.png",
    "chart3_quebec_top10_market.png": "outputs/figures/chart3_quebec_top10_market.png",
    "chart4_canada_benchmark.png": "outputs/figures/chart4_canada_benchmark.png",
    "canada_ai_vs_us_dependency.png": "outputs/figures/canada_ai_vs_us_dependency.png"
}

allowed_functions = {
    "read_csv",
    "to_csv",
    "savefig",
    "read_excel",
    "to_excel"
}

# =====================================================
# 2. CHECK BACKUP
# =====================================================

if not BACKUP.exists():
    raise FileNotFoundError(
        "Original script backup not found."
    )

# =====================================================
# 3. FIX PATHS USING ORIGINAL SCRIPTS
# =====================================================

updated = 0
failed = 0
total_replacements = 0

for original_script in sorted(BACKUP.rglob("*.py")):

    relative_path = original_script.relative_to(BACKUP)
    target_script = SCRIPTS / relative_path

    source = original_script.read_text(
        encoding="utf-8-sig"
    )

    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        print(f"[ERROR ORIGINAL] {relative_path}: {error}")
        failed += 1
        continue

    # AST column offsets use UTF-8 bytes
    source_bytes = source.encode("utf-8")
    lines = source_bytes.splitlines(keepends=True)

    offsets = [0]

    for line in lines:
        offsets.append(offsets[-1] + len(line))

    edits = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        if isinstance(node.func, ast.Attribute):
            function_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            function_name = node.func.id
        else:
            continue

        if function_name not in allowed_functions:
            continue

        if not node.args:
            continue

        argument = node.args[0]

        if not isinstance(argument, ast.Constant):
            continue

        if not isinstance(argument.value, str):
            continue

        filename = argument.value

        if filename not in file_mapping:
            continue

        start = (
            offsets[argument.lineno - 1]
            + argument.col_offset
        )

        end = (
            offsets[argument.end_lineno - 1]
            + argument.end_col_offset
        )

        new_path = file_mapping[filename]

        replacement = (
            f'(REPO_ROOT / "{new_path}")'
        ).encode("utf-8")

        edits.append((start, end, replacement))

    # Replace from bottom to top
    for start, end, replacement in sorted(
        edits, reverse=True
    ):
        source_bytes = (
            source_bytes[:start]
            + replacement
            + source_bytes[end:]
        )

    content = source_bytes.decode("utf-8")

    if edits:

        depth = len(
            target_script.relative_to(ROOT).parts
        ) - 1

        header = (
            "\n# Repository-relative paths\n"
            "from pathlib import Path\n"
            f"REPO_ROOT = Path(__file__).resolve().parents[{depth}]\n\n"
        )

        # Preserve module docstrings and future imports
        insertion_line = 0

        for i, statement in enumerate(tree.body):

            if (
                i == 0
                and isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            ):
                insertion_line = statement.end_lineno
                continue

            if (
                isinstance(statement, ast.ImportFrom)
                and statement.module == "__future__"
            ):
                insertion_line = statement.end_lineno
                continue

            break

        content_lines = content.splitlines(keepends=True)
        content_lines.insert(insertion_line, header)
        content = "".join(content_lines)

    # Validate syntax before saving
    try:
        compile(content, str(target_script), "exec")

    except SyntaxError as error:
        print(f"[ERROR] {relative_path}: {error}")
        failed += 1
        continue

    target_script.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    target_script.write_text(
        content,
        encoding="utf-8"
    )

    updated += 1
    total_replacements += len(edits)

    print(
        f"[OK] {relative_path}: "
        f"{len(edits)} paths corrected"
    )

# =====================================================
# 4. CREATE REQUIRED DIRECTORIES
# =====================================================

for folder in [
    "data/raw",
    "data/processed",
    "outputs/tables",
    "outputs/figures"
]:
    (ROOT / folder).mkdir(
        parents=True,
        exist_ok=True
    )

# =====================================================
# 5. SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("PATH CORRECTION COMPLETE")
print("=" * 60)

print(f"Scripts processed: {updated}")
print(f"Paths corrected: {total_replacements}")
print(f"Errors: {failed}")

print("\nOriginal backup preserved.")

if failed:
    raise SystemExit(1)
