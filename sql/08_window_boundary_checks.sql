-- 小型独立边界样本：缺失日期、包含左边界、排除当天。
WITH daily(event_day,claims,expected_7d) AS (
    VALUES (DATE '2016-01-01',2,0),
           (DATE '2016-01-08',3,2),
           (DATE '2016-01-10',5,3),
           (DATE '2016-01-16',1,5)
), calculated AS (
    SELECT *,COALESCE(SUM(claims) OVER (
        ORDER BY event_day-DATE '2016-01-01'
        RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING
    ),0) AS actual_7d FROM daily
)
SELECT event_day,expected_7d,actual_7d,expected_7d=actual_7d AS matches
FROM calculated ORDER BY event_day;

-- 1月1日领取，1月16日结束时才观察完整；1月17日开始可用于历史标签。
WITH cases(current_day,expected_visible) AS (
    VALUES (DATE '2016-01-16',false),(DATE '2016-01-17',true)
)
SELECT current_day,DATE '2016-01-01'+15<current_day AS label_visible,
       (DATE '2016-01-01'+15<current_day)=expected_visible AS matches
FROM cases ORDER BY current_day;
