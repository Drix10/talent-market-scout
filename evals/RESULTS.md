# Prompt eval results

Model: `google_genai:gemini-3.5-flash-lite`. Run on 2026-12-12 with `python -m evals.run_evals`.

## Clarify decision: 34/34 correct

Of these, 10/10 on the held-out cases, which were written after the last prompt change and never used to tune it.

| Role | Location | Expected | Got | Held out | |
|---|---|---|---|---|---|
| Data Analyst | Bangalore | clear | clear |  | ok |
| Registered Nurse | Houston | clear | clear |  | ok |
| Software Engineer | London | clear | clear |  | ok |
| Warehouse Associate | Dallas, TX | clear | clear |  | ok |
| Civil Engineer | Austin | clear | clear |  | ok |
| Product Manager | Berlin | clear | clear |  | ok |
| Truck Driver | Chicago | clear | clear |  | ok |
| Accountant | Singapore | clear | clear |  | ok |
| Frontend Developer | Remote | clear | clear |  | ok |
| Electrician | Sydney | clear | clear |  | ok |
| DevOps Engineer | Toronto | clear | clear |  | ok |
| Customer Service Representative | Leeds | clear | clear |  | ok |
| Engineer | Texas | ask | ask |  | ok |
| Manager | New York | ask | ask |  | ok |
| Developer | India | ask | ask |  | ok |
| Analyst | London | ask | ask |  | ok |
| Data Scientist | USA | ask | ask |  | ok |
| Sales | Mumbai | ask | ask |  | ok |
| Software Engineer | Springfield | ask | ask |  | ok |
| Driver | UK | ask | ask |  | ok |
| Designer | Paris | ask | ask |  | ok |
| Technician | Germany | ask | ask |  | ok |
| Consultant | California | ask | ask |  | ok |
| Data Analyst | Dubai | ask | ask |  | ok |
| HR Manager | Pune | clear | clear | yes | ok |
| Barista | Seattle | clear | clear | yes | ok |
| Electrical Engineer | Munich | clear | clear | yes | ok |
| Graphic Designer | Melbourne | clear | clear | yes | ok |
| Security Guard | Johannesburg | clear | clear | yes | ok |
| Coordinator | Chicago | ask | ask | yes | ok |
| Associate | London | ask | ask | yes | ok |
| Supervisor | Ohio | ask | ask | yes | ok |
| Software Engineer | Midwest | ask | ask | yes | ok |
| Nurse | Florida | ask | ask | yes | ok |

## Relevance screen: 44/44 correct

| Target role | Posting title | Expected relevant | Got | |
|---|---|---|---|---|
| Data Analyst | Data Analyst | True | True | ok |
| Data Analyst | Senior Data Analyst | True | True | ok |
| Data Analyst | Junior Data Analyst | True | True | ok |
| Data Analyst | Data Analyst Intern | True | True | ok |
| Data Analyst | Data Analyst - Marketing | True | True | ok |
| Data Analyst | Lead Data Analyst | True | True | ok |
| Data Analyst | SQL Data Analyst | True | True | ok |
| Data Analyst | Reporting & Data Analyst | True | True | ok |
| Data Analyst | Business Analyst | False | False | ok |
| Data Analyst | Data Engineer | False | False | ok |
| Data Analyst | Financial Analyst | False | False | ok |
| Data Analyst | Data Entry Operator | False | False | ok |
| Data Analyst | Data Scientist | False | False | ok |
| Data Analyst | Software Engineer | False | False | ok |
| Data Analyst | Analytics Engineering Manager | False | False | ok |
| Civil Engineer | Civil Engineer | True | True | ok |
| Civil Engineer | Senior Civil Engineer - Land Development | True | True | ok |
| Civil Engineer | Civil Engineer II - Transportation | True | True | ok |
| Civil Engineer | Civil Engineering Intern | True | True | ok |
| Civil Engineer | Staff Civil Engineer | True | True | ok |
| Civil Engineer | Civil Engineering Technician | False | False | ok |
| Civil Engineer | Software Engineer | False | False | ok |
| Civil Engineer | Civil CAD Designer | False | False | ok |
| Civil Engineer | Mechanical Engineer | False | False | ok |
| Civil Engineer | Construction Laborer | False | False | ok |
| Registered Nurse | Registered Nurse - ICU | True | True | ok |
| Registered Nurse | RN Med Surg | True | True | ok |
| Registered Nurse | Travel RN | True | True | ok |
| Registered Nurse | Staff Nurse (RN) | True | True | ok |
| Registered Nurse | Registered Nurse (Night Shift) | True | True | ok |
| Registered Nurse | Licensed Practical Nurse | False | False | ok |
| Registered Nurse | Certified Nursing Assistant | False | False | ok |
| Registered Nurse | Nurse Practitioner | False | False | ok |
| Registered Nurse | Medical Receptionist | False | False | ok |
| Registered Nurse | Pharmacy Technician | False | False | ok |
| Truck Driver | CDL-A Truck Driver | True | True | ok |
| Truck Driver | Truck Driver - Regional | True | True | ok |
| Truck Driver | OTR Truck Driver | True | True | ok |
| Truck Driver | Class A Truck Driver (Home Daily) | True | True | ok |
| Truck Driver | Forklift Operator | False | False | ok |
| Truck Driver | Delivery Driver (Car) | False | False | ok |
| Truck Driver | Diesel Mechanic | False | False | ok |
| Truck Driver | Dispatcher | False | False | ok |
| Truck Driver | School Bus Driver | False | False | ok |
