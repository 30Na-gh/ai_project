/* M11: offline RTL Persian UI logic — plain JS, zero dependencies, zero CDN. */
(function () {
  "use strict";

  var FA_DIGITS = "۰۱۲۳۴۵۶۷۸۹";
  var SAMPLE_QUERIES = [
    "مرخصی استحقاقی کارکنان",
    "وام تسهیلات بانکی",
    "مقررات ارتقای اعضای هیئت علمی",
    "امنیت فناوری اطلاعات",
    "جریمه تأخیر مالیات"
  ];
  var STATE_LABELS = {
    valid: "معتبر", repealed: "منسوخ", amended: "اصلاح‌شده",
    superseded: "جایگزین‌شده", unknown: "نامشخص"
  };

  function $(id) { return document.getElementById(id); }
  function faDigits(value) {
    return String(value == null ? "" : value).replace(/\d/g, function (d) { return FA_DIGITS[+d]; });
  }
  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function show(node) { node.classList.remove("hidden"); }
  function hide(node) { node.classList.add("hidden"); }

  function postJson(url, payload) {
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }).then(function (res) { return res.json().then(function (body) { return { status: res.status, body: body }; }); });
  }
  function getJson(url) {
    return fetch(url).then(function (res) { return res.json().then(function (body) { return { status: res.status, body: body }; }); });
  }

  /* ---------------- tabs ---------------- */
  var evalLoaded = false;
  $("tabs").addEventListener("click", function (evt) {
    var button = evt.target.closest(".tab");
    if (!button) return;
    document.querySelectorAll(".tab").forEach(function (t) { t.classList.remove("active"); });
    document.querySelectorAll(".view").forEach(function (v) { v.classList.remove("active"); });
    button.classList.add("active");
    $("view-" + button.dataset.view).classList.add("active");
    if (button.dataset.view === "eval" && !evalLoaded) loadEval();
  });

  /* ---------------- result cards ---------------- */
  function versionChainHtml(chain) {
    if (!chain || !chain.length) return "";
    var items = chain.map(function (v) {
      return "<li><strong>" + faDigits(v.date) + "</strong>: " + escapeHtml(v.text) +
        (v.source ? " <span class='citation'>(" + escapeHtml(v.source) + ")</span>" : "") + "</li>";
    }).join("");
    return "<details><summary>زنجیره نسخه‌ها (" + faDigits(chain.length) + ")</summary>" +
      "<ol class='version-chain'>" + items + "</ol></details>";
  }

  function reasoningHtml(card) {
    var citations = (card.citations || []).map(function (c) {
      return "<li>" + escapeHtml(c.source_ref_fa || c.source) +
        " — <strong>" + escapeHtml(c.relation_label_fa) + "</strong> ← " +
        escapeHtml(c.target_ref_fa || c.target) +
        " <span class='citation'>(" + faDigits(c.effective_date) + ")</span>" +
        (c.low_confidence_flag ? " <span class='badge st-amended'>اطمینان پایین</span>" : "") + "</li>";
    }).join("");
    return "<details><summary>مسیر استدلال و استنادها</summary>" +
      "<p class='reason-sentence'>" + escapeHtml(card.explanation_text) + "</p>" +
      (citations ? "<ul class='reasoning'>" + citations + "</ul>" : "") +
      "</details>";
  }

  function cardHtml(card) {
    var state = card.state || "unknown";
    var html = "<article class='card st-" + state + "' data-id='" + escapeHtml(card.clause_id) + "'>" +
      "<div class='card-head'>" +
      "<span class='badge st-" + state + "'>" + escapeHtml(card.state_label_fa || STATE_LABELS[state]) + "</span>" +
      "<span class='card-title'>" + escapeHtml(card.title) + "</span>" +
      (card.score != null ? "<span class='score'>score " + Number(card.score).toFixed(3) + "</span>" : "") +
      "</div>" +
      "<div class='card-sub'>" + escapeHtml(card.clause_type) + " " + escapeHtml(card.number) +
      " — " + escapeHtml(card.clause_id) + " — تاریخ: " + faDigits(card.date) +
      " — موضوع: " + escapeHtml(card.topic) + "</div>" +
      "<p class='card-text'>" + escapeHtml(card.text) + "</p>";
    if (state === "amended" && card.current_text) {
      html += "<div class='current-text'><span class='label'>متن جاری (اصلاح‌شده):</span> " +
        escapeHtml(card.current_text) + "</div>";
    }
    html += versionChainHtml(card.version_chain);
    html += reasoningHtml(card);
    html += "<div class='card-actions'><button type='button' class='btn graph-btn'>نمایش زیرگراف</button></div>";
    html += "</article>";
    return html;
  }

  function renderCards(container, results) {
    container.innerHTML = (results || []).map(cardHtml).join("");
  }

  document.addEventListener("click", function (evt) {
    var button = evt.target.closest(".graph-btn");
    if (!button) return;
    var cardEl = button.closest(".card");
    var id = cardEl.dataset.id;
    getJson("/clause/" + encodeURIComponent(id)).then(function (res) {
      if (res.status !== 200) return;
      var card = res.body;
      var ids = [id];
      (card.reason_edges || []).forEach(function (e) { ids.push(e.source); ids.push(e.target); });
      (card.citations || []).forEach(function (c) { ids.push(c.source); ids.push(c.target); });
      var unique = ids.filter(function (v, i, a) { return v && a.indexOf(v) === i; });
      return getJson("/graph?ids=" + encodeURIComponent(unique.join(","))).then(function (g) {
        openGraph(g.body);
      });
    });
  });

  /* ---------------- graph modal ---------------- */
  function openGraph(data) {
    var legend = $("graph-legend");
    var keys = Object.keys(GraphViewer.RELATION_COLORS).map(function (rel) {
      var labels = { repeal: "لغو", amend: "اصلاح", supplement: "الحاق", exception: "استثنا", supersede: "جایگزینی" };
      return "<span class='edge-key'><span class='edge-line' style='background:" +
        GraphViewer.RELATION_COLORS[rel] + "'></span>" + labels[rel] + "</span>";
    }).join("");
    legend.innerHTML = keys;
    show($("graph-modal"));
    GraphViewer.render($("graph-svg"), data);
  }
  $("graph-close").addEventListener("click", function () { hide($("graph-modal")); });
  $("graph-modal").addEventListener("click", function (evt) {
    if (evt.target === $("graph-modal")) hide($("graph-modal"));
  });

  /* ---------------- search view ---------------- */
  SAMPLE_QUERIES.forEach(function (text) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "sample";
    button.textContent = text;
    button.addEventListener("click", function () {
      $("q").value = text;
      $("search-form").requestSubmit();
    });
    $("sample-queries").appendChild(button);
  });

  function jalaliInput(value) {
    var trimmed = (value || "").trim();
    if (!trimmed) return null;
    var latin = trimmed.replace(/[۰-۹]/g, function (d) { return String("۰۱۲۳۴۵۶۷۸۹".indexOf(d)); })
      .replace(/[٠-٩]/g, function (d) { return String("٠١٢٣٤٥٦٧٨٩".indexOf(d)); });
    var m = latin.match(/^(\d{4})[\/\-](\d{1,2})[\/\-](\d{1,2})$/);
    if (!m) return trimmed;
    return m[1] + "/" + ("0" + m[2]).slice(-2) + "/" + ("0" + m[3]).slice(-2);
  }

  $("search-form").addEventListener("submit", function (evt) {
    evt.preventDefault();
    hide($("search-error")); hide($("search-meta"));
    $("results").innerHTML = "";
    var payload = {
      query: $("q").value,
      mode: $("mode").value,
      method: $("method").value,
      expansion: $("expansion").value,
      as_of: jalaliInput($("as_of").value),
      k: 10
    };
    postJson("/search", payload).then(function (res) {
      var body = res.body;
      if (body.error_fa) {
        $("search-error").textContent = body.error_fa;
        show($("search-error"));
        return;
      }
      var meta = "تعداد نتایج: " + faDigits(body.results.length) +
        " — تاریخ مرجع: " + faDigits(body.as_of) +
        " — حالت: " + (body.mode === "llm" ? "با LLM" : "بدون LLM");
      if (body.expansion) {
        meta += " — گره‌های بازدیدشده: " + faDigits(body.expansion.visited_count) +
          " — زمان گسترش: " + faDigits(body.expansion.elapsed_ms.toFixed(1)) + " میلی‌ثانیه";
      }
      if (body.llm_status && body.llm_status.message_fa) meta += " — " + body.llm_status.message_fa;
      $("search-meta").textContent = meta;
      show($("search-meta"));
      renderCards($("results"), body.results);
    });
  });

  /* ---------------- add circular form ---------------- */
  function clauseRowHtml(index) {
    return "<div class='clause-row'>" +
      "<div class='field'><label>شماره</label><input class='c-number' type='text' value='" + index + "'></div>" +
      "<div class='field'><label>نوع</label><select class='c-type'>" +
      "<option value='بند'>بند</option><option value='ماده'>ماده</option><option value='تبصره'>تبصره</option>" +
      "</select></div>" +
      "<div class='field grow'><label>متن بند (فارسی؛ ارجاع‌ها خودکار استخراج می‌شوند)</label>" +
      "<textarea class='c-text' placeholder='مثلاً: بند ۱ بخشنامه شماره ۱۳۹۹/۱۰۱ مورخ ۱۳۹۹/۰۲/۰۹ به‌طور کامل لغو می‌گردد.'></textarea></div>" +
      "<button type='button' class='btn remove-row'>حذف</button></div>";
  }
  function addClauseRow() {
    var container = $("doc-clauses");
    var wrapper = document.createElement("div");
    wrapper.innerHTML = clauseRowHtml(container.children.length + 1);
    container.appendChild(wrapper.firstChild);
  }
  addClauseRow();
  $("add-clause-row").addEventListener("click", addClauseRow);
  $("doc-clauses").addEventListener("click", function (evt) {
    if (evt.target.closest(".remove-row")) {
      var row = evt.target.closest(".clause-row");
      if ($("doc-clauses").children.length > 1) row.remove();
    }
  });

  $("doc-form").addEventListener("submit", function (evt) {
    evt.preventDefault();
    var message = $("doc-message");
    message.className = "hidden";
    var clauses = Array.prototype.map.call($("doc-clauses").children, function (row) {
      return {
        number: row.querySelector(".c-number").value.trim() || "1",
        clause_type: row.querySelector(".c-type").value,
        text: row.querySelector(".c-text").value.trim()
      };
    });
    var payload = {
      title: $("doc-title").value.trim(),
      date: jalaliInput($("doc-date").value),
      doc_id: $("doc-id").value.trim() || null,
      clauses: clauses
    };
    postJson("/documents", payload).then(function (res) {
      var body = res.body;
      if (res.status !== 200 || body.error_fa) {
        message.textContent = body.error_fa || "خطا در ثبت بخشنامه.";
        message.className = "err";
        return;
      }
      message.textContent = body.message_fa + " (شناسه: " + body.doc_id +
        "، بندها: " + faDigits(body.added_clause_ids.length) +
        "، ارجاع‌های استخراج‌شده: " + faDigits(body.added_edges.length) + ")";
      message.className = "ok";
    });
  });

  /* ---------------- compare view ---------------- */
  $("compare-form").addEventListener("submit", function (evt) {
    evt.preventDefault();
    hide($("compare-error"));
    $("baseline-results").innerHTML = "";
    $("full-results").innerHTML = "";
    postJson("/compare", {
      query: $("cq").value,
      as_of: jalaliInput($("cas_of").value),
      k: 10
    }).then(function (res) {
      var body = res.body;
      if (body.error_fa) {
        $("compare-error").textContent = body.error_fa;
        show($("compare-error"));
        return;
      }
      $("baseline-label").textContent = body.baseline.label_fa;
      $("full-label").textContent = body.full.label_fa;
      if (body.baseline.error_fa) {
        $("baseline-results").innerHTML = "<div class='error'>" + escapeHtml(body.baseline.error_fa) + "</div>";
      } else {
        renderCards($("baseline-results"), body.baseline.results);
      }
      if (body.full.error_fa) {
        $("full-results").innerHTML = "<div class='error'>" + escapeHtml(body.full.error_fa) + "</div>";
      } else {
        renderCards($("full-results"), body.full.results);
      }
    });
  });

  /* ---------------- eval view ---------------- */
  function loadEval() {
    evalLoaded = true;
    getJson("/eval/results").then(function (res) {
      var body = res.body;
      var message = $("eval-message");
      if (body.message_fa) { message.textContent = body.message_fa; show(message); }
      else hide(message);
      $("eval-tables").innerHTML = (body.tables || []).map(function (table) {
        var head = "<tr>" + table.columns.map(function (c) { return "<th>" + escapeHtml(c) + "</th>"; }).join("") + "</tr>";
        var rows = table.rows.map(function (row) {
          return "<tr>" + row.map(function (cell) { return "<td>" + escapeHtml(cell) + "</td>"; }).join("") + "</tr>";
        }).join("");
        return "<div class='eval-table panel'><h3>" + escapeHtml(table.name) + "</h3>" +
          "<table>" + head + rows + "</table></div>";
      }).join("");
      $("eval-charts").innerHTML = (body.charts || []).map(function (chart) {
        return "<figure class='chart-box'><img src='" + escapeHtml(chart.url) +
          "' alt='" + escapeHtml(chart.name) + "'><figcaption class='caption'>" +
          escapeHtml(chart.name) + "</figcaption></figure>";
      }).join("");
      var analysis = body.error_analysis;
      var cases = analysis && (analysis.cases || analysis.errors || (Array.isArray(analysis) ? analysis : []));
      $("eval-errors").innerHTML = (cases || []).map(function (item) {
        return "<div class='error-case'><strong>" + escapeHtml(item.category || item.type || "خطا") +
          "</strong>: " + escapeHtml(item.description || item.reason || JSON.stringify(item)) + "</div>";
      }).join("");
    });
  }
  $("eval-refresh").addEventListener("click", loadEval);
})();