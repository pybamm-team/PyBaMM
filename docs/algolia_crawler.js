new Crawler({
  rateLimit: 8,
  maxDepth: 10,
  maxUrls: 5000,
  startUrls: ["https://docs.pybamm.org/en/stable/"],
  renderJavaScript: false,
  sitemaps: [],
  ignoreCanonicalTo: false,
  discoveryPatterns: ["https://docs.pybamm.org/en/stable/**"],
  exclusionPatterns: [
    "https://docs.pybamm.org/en/stable/_modules/**",
    "https://docs.pybamm.org/en/stable/genindex.html",
    "https://docs.pybamm.org/en/stable/py-modindex.html",
    "https://docs.pybamm.org/en/stable/search.html",
  ],
  schedule: "every 1 day at 6:53 pm",
  actions: [
    {
      indexName: "pybamm",
      pathsToMatch: ["https://docs.pybamm.org/en/stable/**"],
      recordExtractor: ({ $, helpers }) => {
        $(".headerlink").remove();
        // An API entry is titled by its full name, without the parameter list
        $("article.bd-article dt.sig").each((_, entry) => {
          const name =
            $(entry).find(".sig-prename").text() +
            $(entry).find(".sig-name").text();
          $(entry).text(name);
        });
        // .github/scripts/check_docsearch_index.py compares this with the latest release
        const version = $('meta[name="docsearch:version"]').attr("content");
        return helpers
          .docsearch({
            recordProps: {
              lvl0: {
                selectors: ".bd-breadcrumbs li:nth-child(2)",
                defaultValue: "Documentation",
              },
              lvl1: "article.bd-article h1",
              lvl2: [
                "article.bd-article h2",
                "article.bd-article dl.py.class > dt",
                "article.bd-article dl.py.function > dt",
              ],
              lvl3: [
                "article.bd-article h3",
                "article.bd-article dl.py.method > dt",
                "article.bd-article dl.py.property > dt",
                "article.bd-article dl.py.attribute > dt",
              ],
              lvl4: "article.bd-article h4",
              lvl5: "article.bd-article h5",
              lvl6: "article.bd-article h6",
              content:
                "article.bd-article p, article.bd-article li, article.bd-article td",
            },
            indexHeadings: true,
            aggregateContent: true,
            recordVersion: "v3",
          })
          .map((record) => ({ ...record, version }));
      },
    },
  ],
  safetyChecks: { beforeIndexPublishing: { maxLostRecordsPercentage: 10 } },
  initialIndexSettings: {
    pybamm: {
      attributesForFaceting: ["type", "lang"],
      attributesToRetrieve: [
        "hierarchy",
        "content",
        "anchor",
        "url",
        "url_without_anchor",
        "type",
      ],
      attributesToHighlight: ["hierarchy", "content"],
      attributesToSnippet: ["content:10"],
      camelCaseAttributes: ["hierarchy", "content"],
      searchableAttributes: [
        "unordered(hierarchy.lvl0)",
        "unordered(hierarchy.lvl1)",
        "unordered(hierarchy.lvl2)",
        "unordered(hierarchy.lvl3)",
        "unordered(hierarchy.lvl4)",
        "unordered(hierarchy.lvl5)",
        "unordered(hierarchy.lvl6)",
        "content",
      ],
      distinct: true,
      attributeForDistinct: "url",
      customRanking: [
        "desc(weight.pageRank)",
        "desc(weight.level)",
        "asc(weight.position)",
      ],
      ranking: [
        "words",
        "filters",
        "typo",
        "attribute",
        "proximity",
        "exact",
        "custom",
      ],
      highlightPreTag: '<span class="algolia-docsearch-suggestion--highlight">',
      highlightPostTag: "</span>",
      minWordSizefor1Typo: 3,
      minWordSizefor2Typos: 7,
      allowTyposOnNumericTokens: false,
      minProximity: 1,
      ignorePlurals: true,
      advancedSyntax: true,
      attributeCriteriaComputedByMinProximity: true,
      removeWordsIfNoResults: "allOptional",
    },
  },
  appId: "BXYTEF2JI8",
});
