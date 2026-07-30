/**
 * 私人医生全局页面壳层。
 * 为所有功能页面提供一致的品牌标题和跨页面导航。
 */
document.addEventListener("DOMContentLoaded", () => {
    if (document.body.classList.contains("personal-doctor-home")) return;

    const currentPath = window.location.pathname;
    const navItems = [
        { href: "/", icon: "fa-comment-medical", label: "健康咨询" },
        { href: "/patients", icon: "fa-user-injured", label: "患者中心" },
        { href: "/body_monitor", icon: "fa-wave-square", label: "健康监测" },
        { href: "/rehab_assessment", icon: "fa-walking", label: "康复管理" },
        { href: "/doctor/lobby", icon: "fa-user-md", label: "医生大厅" },
        { href: "/patient_materials", icon: "fa-file-medical-alt", label: "健康资料" },
    ];

    const aliases = {
        "/profile": "/patients",
        "/video_room": "/doctor/lobby",
        "/queue": "/",
        "/logs": "/",
    };
    const activePath = aliases[currentPath] || currentPath;

    const shell = document.createElement("header");
    shell.className = "topbar";
    shell.innerHTML = `
        <a class="brand" href="/" aria-label="私人医生首页">
            <span class="brand-mark"><i class="fas fa-heartbeat"></i></span>
            <span><strong>私人医生系统</strong><small>Personal Health Companion</small></span>
        </a>
        <nav class="primary-nav" aria-label="主要功能">
            ${navItems.map((item) => `
                <a href="${item.href}" class="${activePath === item.href ? "active" : ""}">
                    <i class="fas ${item.icon}"></i><span>${item.label}</span>
                </a>
            `).join("")}
        </nav>
        <div class="topbar-actions">
            <span class="privacy-pill"><i class="fas fa-shield-alt"></i> 隐私保护</span>
            <button class="language-button" type="button" aria-label="切换语言">
                <i class="fas fa-globe"></i><span data-i18n="common.switchLang">English</span>
            </button>
        </div>
    `;

    document.body.classList.add("has-page-shell");
    document.body.insertBefore(shell, document.body.firstChild);

    shell.querySelector(".language-button").addEventListener("click", () => {
        if (window.I18N && typeof window.I18N.toggle === "function") {
            window.I18N.toggle();
        }
    });
});
