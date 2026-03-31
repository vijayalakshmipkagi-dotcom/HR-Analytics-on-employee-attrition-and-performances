SHOW TABLES;

DESCRIBE employee_attrition;

SELECT * 
FROM employee_attrition
LIMIT 10;

SELECT COUNT(*) AS total_records
FROM employee_attrition;

SELECT COUNT(*) AS total_records
FROM employee_attrition;

SELECT Attrition, COUNT(*) AS total
FROM employee_attrition
GROUP BY Attrition;

SELECT Department, COUNT(*) AS total_employees
FROM employee_attrition
GROUP BY Department;

SELECT MAX(MonthlyIncome) AS highest_salary
FROM employee_attrition;

SELECT COUNT(*) AS overtime_employees
FROM employee_attrition
WHERE OverTime = 'Yes';