-- ============================================================================
-- AgentWeather SQL Curriculum — Day 2
-- Source: SQLBolt Lessons 4–6 (DISTINCT, ORDER BY, LIMIT/OFFSET, INNER JOIN)
-- ============================================================================

-- Lesson 4: Filtering and sorting query results
SELECT DISTINCT director FROM movies ORDER BY director ASC;
SELECT * FROM movies ORDER BY year DESC LIMIT 4;
SELECT * FROM movies ORDER BY title ASC LIMIT 5;
SELECT * FROM movies ORDER BY title ASC LIMIT 5 OFFSET 5;

-- Lesson 5: Review of Simple SELECT Queries
SELECT city, population FROM north_american_cities WHERE country = 'Canada';
SELECT * FROM north_american_cities WHERE country = 'United States' ORDER BY latitude DESC;
SELECT * FROM north_american_cities WHERE longitude < -87.629798 ORDER BY longitude ASC;
SELECT * FROM north_american_cities WHERE country = 'Mexico' ORDER BY population DESC LIMIT 2;
SELECT * FROM north_american_cities WHERE country = 'United States' ORDER BY population DESC LIMIT 2 OFFSET 2;

-- Lesson 6: Multi-table queries with INNER JOIN
SELECT title, domestic_sales, international_sales
FROM movies
INNER JOIN boxoffice ON movies.id = boxoffice.movie_id;

SELECT title, domestic_sales, international_sales
FROM movies
INNER JOIN boxoffice ON movies.id = boxoffice.movie_id
WHERE international_sales > domestic_sales;

SELECT title, rating
FROM movies
INNER JOIN boxoffice ON movies.id = boxoffice.movie_id
ORDER BY rating DESC;