-- LESSON 1: SELECT Queries
SELECT title FROM movies;
SELECT director FROM movies;
SELECT title, director FROM movies;
SELECT title, year FROM movies;
SELECT * FROM movies;

-- LESSON 2: Numeric WHERE
SELECT * FROM movies WHERE id = 6;
SELECT * FROM movies WHERE year BETWEEN 2000 AND 2010;
SELECT * FROM movies WHERE year NOT BETWEEN 2000 AND 2010;
SELECT title, year FROM movies WHERE id <= 5;

-- LESSON 3: Text LIKE & =
SELECT * FROM movies WHERE title LIKE 'Toy Story%';
SELECT * FROM movies WHERE director = 'John Lasseter';
SELECT title, director FROM movies WHERE director != 'John Lasseter';
SELECT * FROM movies WHERE title LIKE 'WALL-%';