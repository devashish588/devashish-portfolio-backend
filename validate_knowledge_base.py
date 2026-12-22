"""
validate_knowledge_base.py — Phase 3 knowledge-base validator
Validates source files BEFORE ingestion per Phase 3 spec.
"""
import pathlib, re, sys
from collections import Counter, defaultdict

DATA_DIR = pathlib.Path("data")
REQUIRED_FILES = ["background.txt", "projects.txt", "resume.txt"]

# Expected major sections (headings) per file
EXPECTED_SECTIONS = {
    "background.txt": [
        "ABOUT DEVASHISH:",
        "THE IOT TO AI TRANSITION:",
        "CURRENT FOCUS:",
        "WORK EXPERIENCE SUMMARY:",
        "APPROACH TO ENGINEERING:",
        "CERTIFICATIONS AND CREDENTIALS:",
        "LEADERSHIP AND EXTRACURRICULARS:",
        "LOCATION AND AVAILABILITY:",
        "CONTACT INFORMATION:",
        "HOW TO REACH DEVASHISH:",
        "WHAT MAKES DEVASHISH UNIQUE:",
    ],
    "resume.txt": [
        "PROFESSIONAL SUMMARY:",
        "EDUCATION:",
        "WORK EXPERIENCE:",
        "TECHNICAL SKILLS:",
        "CERTIFICATIONS:",
        "CONTACT INFORMATION:",
    ],
    "projects.txt": [
        "PROJECT 1: APPLYR",
        "PROJECT 2: TASKERZZZ",
        "PROJECT 3: RAG DOCUMENT SEARCH ENGINE",
    ],
}

# Project completeness expectations
PROJECT_EXPECTED_FIELDS = ["title", "description", "tech stack", "architecture", "link"]

def check_required_files():
    print("=== Required files ===")
    ok = True
    for fname in REQUIRED_FILES:
        p = DATA_DIR / fname
        exists = p.exists()
        print(f"  {fname}: {'PASS' if exists else 'FAIL'}")
        if not exists:
            ok = False
        else:
            size = p.stat().st_size
            print(f"    size {size} bytes")
            if size == 0:
                print(f"    FAIL: empty file")
                ok = False
    return ok

def check_empty_content():
    print("\n=== Empty content ===")
    ok = True
    for fname in REQUIRED_FILES:
        p = DATA_DIR / fname
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        if not txt.strip():
            print(f"  {fname}: FAIL empty")
            ok = False
        else:
            print(f"  {fname}: PASS ({len(txt)} chars)")
    return ok

def check_headings():
    print("\n=== Headings ===")
    overall = True
    for fname, expected in EXPECTED_SECTIONS.items():
        p = DATA_DIR / fname
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        missing = []
        for exp in expected:
            if exp not in txt:
                missing.append(exp)
        if missing:
            print(f"  {fname}: WARNING missing {missing}")
            overall = False
        else:
            print(f"  {fname}: PASS all expected headings present")
    return overall

def check_duplicate_sections():
    print("\n=== Duplicate sections ===")
    # Detect duplicated blocks across files (common sentences >50 chars)
    texts = {f: (DATA_DIR / f).read_text(encoding="utf-8") for f in REQUIRED_FILES if (DATA_DIR / f).exists()}
    # Simple: find exact duplicate sentences
    import re
    all_sents = defaultdict(list)
    for fname, txt in texts.items():
        sents = [s.strip() for s in re.split(r"[.\n]", txt) if len(s.strip())>50]
        for s in sents:
            all_sents[s].append(fname)
    dups = {k:v for k,v in all_sents.items() if len(v)>1}
    if dups:
        print(f"  WARNING: {len(dups)} duplicate sentences across files (useful redundancy)")
        for sent, files in list(dups.items())[:3]:
            print(f"    '{sent[:80]}' in {files}")
        return False  # WARNING, not FAIL
    else:
        print(f"  PASS: no exact duplicate sentences >50 chars")
        return True

def check_tiny_sections():
    print("\n=== Tiny sections ===")
    warnings = 0
    for fname in REQUIRED_FILES:
        p = DATA_DIR / fname
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        # Split by headings (lines ending with : or starting with PROJECT)
        lines = txt.splitlines()
        current = []
        sections = []
        for line in lines:
            s = line.strip()
            if s.endswith(":") or s.startswith("PROJECT") or s.startswith("DEVASHISH BOSE"):
                if current:
                    sections.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            sections.append("\n".join(current))
        for sec in sections:
            if 0 < len(sec.strip()) < 100:
                warnings += 1
                print(f"  WARNING tiny section in {fname}: len {len(sec.strip())} preview '{sec.strip()[:60]}'")
    if warnings==0:
        print(f"  PASS: no tiny sections <100 chars")
        return True
    else:
        print(f"  WARNING: {warnings} tiny sections flagged (header-only, may need merge)")
        return False

def check_project_completeness():
    print("\n=== Project completeness ===")
    p = DATA_DIR / "projects.txt"
    if not p.exists():
        print("  FAIL: projects.txt missing")
        return False
    txt = p.read_text(encoding="utf-8")
    # Find projects by PROJECT header
    projects = re.split(r"(?=PROJECT \d+:)", txt)
    projects = [pr for pr in projects if pr.strip().startswith("PROJECT")]
    print(f"  Found {len(projects)} projects")
    overall = True
    for pr in projects:
        title = pr.splitlines()[0].strip()[:60]
        has_desc = "Description:" in pr
        has_tech = "Tech Stack:" in pr or "Technologies:" in pr
        has_arch = "Architecture" in pr
        has_link = "github.com" in pr.lower() or "https://" in pr
        missing = []
        if not has_desc:
            missing.append("description")
        if not has_tech:
            missing.append("tech stack")
        if not has_arch:
            missing.append("architecture")
        # link is optional but should be present for most
        status = "PASS" if not missing else f"WARNING missing {missing}"
        if missing:
            overall = False
        print(f"    {title}: {status} (link {'yes' if has_link else 'no'})")
    return overall

def check_contact_consistency():
    print("\n=== Contact consistency ===")
    contacts = {}
    for fname in REQUIRED_FILES:
        p = DATA_DIR / fname
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        email = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", txt)
        phone = re.search(r"\(\+91\)\s*\d+", txt)
        github = re.search(r"github\.com/devashish588", txt, re.I)
        linkedin = re.search(r"linkedin\.com/in/devashish-bose", txt, re.I)
        contacts[fname] = {
            "email": email.group(0) if email else None,
            "phone": phone.group(0) if phone else None,
            "github": github.group(0) if github else None,
            "linkedin": linkedin.group(0) if linkedin else None,
        }
    # Compare background vs resume
    bg = contacts.get("background.txt", {})
    rs = contacts.get("resume.txt", {})
    ok = True
    for field in ["email","phone","github","linkedin"]:
        if bg.get(field) and rs.get(field) and bg[field]!=rs[field]:
            print(f"  FAIL conflicting {field}: background={bg[field]} resume={rs[field]}")
            ok=False
        elif bg.get(field) and rs.get(field) and bg[field]==rs[field]:
            print(f"  PASS {field}: {bg[field]} consistent")
        elif bg.get(field) or rs.get(field):
            print(f"  WARNING {field}: only in one file ({bg.get(field) or rs.get(field)})")
    return ok

def check_experience_consistency():
    print("\n=== Experience consistency ===")
    bg = (DATA_DIR / "background.txt").read_text(encoding="utf-8") if (DATA_DIR / "background.txt").exists() else ""
    rs = (DATA_DIR / "resume.txt").read_text(encoding="utf-8") if (DATA_DIR / "resume.txt").exists() else ""
    # Check employers
    employers = ["MedaVida","Praroh Foundation","Ethara AI","Bluestock Fintech","Elevate Labs"]
    ok=True
    for emp in employers:
        in_bg = emp in bg
        in_rs = emp in rs
        if in_bg and in_rs:
            print(f"  PASS {emp} in both")
        elif in_bg or in_rs:
            print(f"  WARNING {emp} only in one file")
            ok=False
        else:
            print(f"  FAIL {emp} missing in both")
            ok=False
    # Check dates
    dates = ["November 2026","February 2026","January 2026","July 2025"]
    for d in dates:
        if d in rs:
            print(f"  PASS date {d} in resume")
        else:
            print(f"  WARNING date {d} not found in resume (background has summary)")
    return ok

def check_education_consistency():
    print("\n=== Education consistency ===")
    bg = (DATA_DIR / "background.txt").read_text(encoding="utf-8") if (DATA_DIR / "background.txt").exists() else ""
    rs = (DATA_DIR / "resume.txt").read_text(encoding="utf-8") if (DATA_DIR / "resume.txt").exists() else ""
    # Check MITS, B.Tech, CGPA, 2026
    checks = {
        "MITS": ("MITS" in bg and "MITS" in rs),
        "B.Tech IoT": ("B.Tech" in bg and "B.Tech" in rs),
        "CGPA 7.44": ("7.44" in rs and "7.44" in bg),
        "2026": ("2026" in bg and "2026" in rs),
    }
    ok=True
    for k,v in checks.items():
        print(f"  {k}: {'PASS' if v else 'WARNING inconsistent/missing'}")
        if not v:
            ok=False
    return ok

def main():
    print("KNOWLEDGE BASE VALIDATION\n" + "="*50)
    results={}
    results["files"]=check_required_files()
    results["empty"]=check_empty_content()
    results["headings"]=check_headings()
    results["duplicates"]=check_duplicate_sections()
    results["tiny"]=check_tiny_sections()
    results["projects"]=check_project_completeness()
    results["contact"]=check_contact_consistency()
    results["experience"]=check_experience_consistency()
    results["education"]=check_education_consistency()

    print("\n"+"="*50)
    print("SUMMARY")
    for k,v in results.items():
        print(f"  {k}: {'PASS' if v else 'WARNING/FAIL'}")
    # Overall
    critical = results["files"] and results["empty"] and results["contact"] and results["education"]
    has_warnings = not (results["duplicates"] and results["tiny"] and results["headings"] and results["projects"])
    if critical and not has_warnings:
        print("\nOverall: PASS")
        return 0
    elif critical and has_warnings:
        print("\nOverall: PASS WITH WARNINGS")
        return 0
    else:
        print("\nOverall: FAIL")
        return 1

if __name__=="__main__":
    sys.exit(main())
