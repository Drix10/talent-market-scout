from scout.analysis.skills import build_aliases, contains_literal, normalise, tidy, verify_literals
from scout.schemas import SkillGroup


def test_normalise():
    assert normalise("  Power   BI. ") == "power bi"
    assert normalise("(SQL)") == "sql"
    assert normalise("C++") == "c++"
    assert normalise(".NET") == ".net"
    assert normalise("- Python,") == "python"


def test_tidy():
    assert tidy("data analysis") == "Data Analysis"
    assert tidy("SQL") == "SQL"
    assert tidy("PostgreSQL") == "PostgreSQL"


def test_contains_literal_ignores_case_and_whitespace():
    text = "Pay is  $40\nan hour, plus bonus"
    assert contains_literal(text, "$40 an HOUR")
    assert not contains_literal(text, "$45 an hour")
    assert not contains_literal(text, "  ")


def test_verify_literals_drops_invented_and_duplicates():
    text = "Need Python and  SQL\nskills"
    kept, dropped = verify_literals(text, ["python", "SQL", "Rust", "sql", " ", "SQL skills"])
    assert kept == ["python", "SQL", "SQL skills"]
    assert dropped == 2  # Rust and the blank; "sql" is a silent duplicate


def test_build_aliases_groups_then_builtins_then_tidy():
    raw = ["Postgres", "postgresql", "Pandas", "k8s", "data analysis", "SQL", "Microsoft Excel"]
    groups = [
        SkillGroup(canonical="PostgreSQL", variants=["Postgres", "postgresql", "Oracle"]),  # Oracle is not in raw
        SkillGroup(canonical="Other", variants=["Postgres", "Pandas"]),  # Postgres is taken; Pandas is not a spelling of "Other"
    ]
    aliases = build_aliases(raw, groups)
    assert aliases == {
        "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "pandas": "Pandas", "k8s": "Kubernetes",
        "data analysis": "Data Analysis", "sql": "SQL", "microsoft excel": "Excel",
    }


def test_build_aliases_without_groups_uses_builtins():
    assert build_aliases(["JS", "Power BI", "powerbi"], []) == {"js": "JavaScript", "power bi": "Power BI", "powerbi": "Power BI"}


def test_merge_of_two_different_products_is_refused():
    raw = ["RSA Archer", "ServiceNow IRM", "GCP", "Google Cloud Platform", "React JS", "React", "Ruby", "Ruby on Rails"]
    groups = [SkillGroup(canonical="ServiceNow IRM", variants=["RSA Archer", "ServiceNow IRM"]),
              SkillGroup(canonical="Google Cloud Platform", variants=["GCP", "Google Cloud Platform"]),
              SkillGroup(canonical="React", variants=["React JS", "React"]),
              SkillGroup(canonical="Ruby on Rails", variants=["Ruby", "Ruby on Rails"])]
    aliases = build_aliases(raw, groups)
    assert aliases["rsa archer"] == "RSA Archer" and aliases["servicenow irm"] == "ServiceNow IRM"
    assert aliases["gcp"] == aliases["google cloud platform"] == "Google Cloud Platform"  # initials count as related
    assert aliases["react js"] == aliases["react"] == "React"  # a short extension of the same word
    assert aliases["ruby"] == "Ruby" and aliases["ruby on rails"] == "Ruby on Rails"  # a language is not its framework
