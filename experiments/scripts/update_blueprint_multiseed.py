"""Update blueprint Table 3 accuracy cells + Section 19 paragraph with 5-seed means."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from docx import Document

SRC = r'MICPRO_revision_blueprint_UPDATED_full_data_collection.docx'
doc = Document(SRC)


def set_cell(table, row, col, text):
    cell = table.rows[row].cells[col]
    if cell.paragraphs:
        cell.paragraphs[0].text = text
    else:
        cell.text = text


def find_table(doc, substring):
    for table in doc.tables:
        if table.rows and substring.lower() in table.rows[0].cells[0].text.lower():
            return table
    return None


t3 = find_table(doc, 'Model')
assert t3 is not None, "Table 3 not found"
# means are the reported numbers; deployed-seed points kept in parens
set_cell(t3, 1, 6, '0.625±0.403 (n=5; deployed 92.70%)')
set_cell(t3, 2, 6, '0.788±0.338 (n=5; deployed 94.69%)')
set_cell(t3, 4, 6, '0.925±0.019 (n=5; deployed 89.58%)')
set_cell(t3, 5, 6, '0.937±0.006 (n=5; deployed 93.56%)')
set_cell(t3, 6, 6, '0.941±0.004 (n=5; deployed 94.03%)')
print("Table 3 accuracy cells — updated")

for p in doc.paragraphs:
    if 'S4 values are existing baseline values' in p.text or 'All topology values are now hardware-measured' in p.text:
        p.text = (
            "All topology values are now hardware-measured; accuracies below are 5-seed means ± SD "
            "(seeds 42, 123, 0, 1, 2), with the deployed-seed point in parentheses. "
            "S1 (small1, 42→16→8→5): 869 params, 0.625±0.403 (deployed 92.70%), 4.88 ms, "
            "662 B static / 678 B peak SRAM, 8,334 B flash — 2/5 seeds collapse to chance. "
            "S2 (small2, 42→24→12→5): 1,397 params, 0.788±0.338 (deployed 94.69%), 7.69 ms, "
            "702 B / 718 B peak, 9,464 B flash — 1/5 seeds collapse; converged-only mean 0.940. "
            "S3 (42→24→12→5): not trained (skipped; small2 already covers this range). "
            "S4 (current, 42→32→16→5): 1,989 params, 0.925±0.019 (deployed 89.58%), 10.66 ms, "
            "1,098 B, 23,778 B flash — stable, no collapses; deployed checkpoint (older train.py recipe) "
            "underperforms all five fresh seeds and stays frozen for hardware-corpus validity. "
            "S5 (large1, 42→48→24→5): 3,365 params, 0.937±0.006 (deployed 93.56%), 17.70 ms, "
            "822 B / 838 B peak, 13,616 B flash. "
            "S6 (large2, 42→64→32→5): 4,997 params, 0.941±0.004 (deployed 94.03%), 25.74 ms, "
            "902 B / 918 B peak, 17,024 B flash. "
            "Key finding: narrow topologies are seed-fragile while current/large topologies are stable "
            "(SD ≤ 0.019); the small2-vs-current gap on converged means (0.940 vs 0.925) sits within ~1 SD."
        )
        print("Section 19 paragraph — updated")
        break

doc.save(SRC)
print(f"Saved: {SRC}")
