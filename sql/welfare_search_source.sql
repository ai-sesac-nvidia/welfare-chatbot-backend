WITH services AS (
    SELECT 'central' AS source, l.serv_id, l.serv_nm AS title, '' AS sido, '' AS sigungu,
           coalesce(d.jur_mnof_nm, l.jur_mnof_nm, l.jur_org_nm) AS org,
           coalesce(d.rprs_ctadr, l.rprs_ctadr) AS contact,
           coalesce(d.wlfare_info_outl_cn, l.serv_dgst) AS summary,
           d.tgtr_dtl_cn AS target_detail, d.slct_crit_cn AS criteria,
           d.alw_serv_cn AS benefit, '' AS apply_guide, d.crtr_yr AS reference_year
    FROM public.central_welfare_list AS l
    LEFT JOIN public.central_welfare_detail AS d ON d.serv_id = l.serv_id
    UNION ALL
    SELECT 'regional', l.serv_id, l.serv_nm, coalesce(l.ctpv_nm, ''), coalesce(l.sgg_nm, ''),
           l.biz_chr_dept_nm, NULL, coalesce(d.serv_dgst, l.serv_dgst),
           d.sprt_trgt_cn, d.slct_crit_cn, d.alw_serv_cn,
           coalesce(d.aply_mtd_cn, l.aply_mtd_nm), NULL
    FROM public.regional_welfare_list AS l
    LEFT JOIN public.regional_welfare_detail AS d ON d.serv_id = l.serv_id
)
SELECT DISTINCT ON (source, serv_id, sido, sigungu)
       source, serv_id, title, sido, sigungu,
       left(concat_ws(E'\n', title, org, summary, target_detail, criteria, benefit, apply_guide), 6000) AS body,
       jsonb_build_object(
           'serv_id', serv_id, 'serv_nm', title,
           'source', CASE source WHEN 'central' THEN '중앙부처' ELSE '지자체' END,
           'region', CASE source WHEN 'central' THEN '전국' ELSE trim(concat_ws(' ', sido, sigungu)) END,
           'org', org, 'contact', contact, 'summary', left(summary, 400),
           'target_detail', left(target_detail, 400), 'criteria', left(criteria, 400),
           'benefit', left(benefit, 400), 'apply_guide', left(apply_guide, 400),
           'reference_year', reference_year
       ) AS payload
FROM services
WHERE nullif(trim(serv_id), '') IS NOT NULL AND nullif(trim(title), '') IS NOT NULL
ORDER BY source, serv_id, sido, sigungu,
         length(concat_ws(' ', summary, target_detail, criteria, benefit, apply_guide)) DESC,
         title, org, contact, summary, target_detail, criteria, benefit, apply_guide, reference_year;
