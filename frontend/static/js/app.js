const API = window.location.origin;
let currentUser = null;
let allProducts = [];
let users = [];
let cart = []; // [{product, qty}]
let lastPage = 'home';
let currentFilter = 'all';

const CAT_ICONS = {medications:'💊',beauty:'💄',hygiene:'🧴',supplements:'💪',baby:'👶',wellness:'❤️'};

// ── Init ──
document.addEventListener('DOMContentLoaded', async () => {
    await Promise.all([loadUsers(), loadProducts()]);
    renderPopular();
});

async function loadUsers() {
    try {
        const r = await fetch(`${API}/api/users`);
        users = await r.json();
        const sel = document.getElementById('userSelect');
        users.forEach(u => sel.add(new Option(`${u.name} (${u.persona.replace(/_/g,' ')})`, u.user_id)));
        renderPersonas();
    } catch(e) { console.error(e); }
}

async function loadProducts() {
    try {
        const r = await fetch(`${API}/api/products`);
        allProducts = await r.json();
    } catch(e) { console.error(e); }
}

// ── Navigation ──
function navigate(page) {
    if (page !== 'detail') lastPage = page === 'cart' ? lastPage : page;
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.getElementById(`page-${page}`).classList.add('active');
    document.querySelectorAll('.nav-link').forEach(l => {
        l.classList.toggle('active', l.dataset.page === page);
    });
    window.scrollTo(0, 0);

    if (page === 'home') refreshHomeRecs();
    if (page === 'products') { renderProductsGrid(); refreshBrowseRecs(); }
    if (page === 'cart') renderCart();
}

// ── Toast ──
function showToast(msg) {
    const t = document.getElementById('toast');
    t.textContent = msg;
    t.classList.add('show');
    setTimeout(() => t.classList.remove('show'), 2500);
}

// ── User Selection ──
function onUserChange() {
    const uid = document.getElementById('userSelect').value;
    currentUser = users.find(u => u.user_id === uid) || null;
    document.querySelectorAll('.persona-card').forEach(c => c.classList.toggle('selected', c.dataset.user === uid));
    refreshHomeRecs();
    refreshBrowseRecs();
}

function selectPersona(uid) {
    document.getElementById('userSelect').value = uid;
    onUserChange();
}

function renderPersonas() {
    const icons = {fitness_health:'💪',beauty_skincare:'💄',family_medications:'👨‍👩‍👧'};
    document.getElementById('personaCards').innerHTML = users.map(u => `
        <div class="persona-card" data-user="${u.user_id}" onclick="selectPersona('${u.user_id}')">
            <div class="persona-type">${icons[u.persona]||'👤'} ${u.persona.replace(/_/g,' ')}</div>
            <h4>${u.name}</h4>
            <p>${u.description}</p>
        </div>
    `).join('');
}

// ── Products Grid ──
function renderProductsGrid() {
    let products = allProducts;
    if (currentFilter !== 'all') products = products.filter(p => p.category === currentFilter);
    const q = (document.getElementById('searchInput')?.value || '').toLowerCase();
    if (q) products = products.filter(p => p.name.toLowerCase().includes(q) || p.brand.toLowerCase().includes(q));
    document.getElementById('productsGrid').innerHTML = products.map(p => productCard(p)).join('');
}

function filterProducts(cat) {
    currentFilter = cat;
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    const btns = document.querySelectorAll('.filter-btn');
    btns.forEach(b => { if (b.textContent.toLowerCase().includes(cat) || (cat==='all' && b.textContent.includes('Todos'))) b.classList.add('active'); });
    renderProductsGrid();
}

function searchProducts() { renderProductsGrid(); }

function renderPopular() {
    const sorted = [...allProducts].sort((a,b) => b.avg_rating - a.avg_rating).slice(0,10);
    document.getElementById('popularProducts').innerHTML = sorted.map(p => productCard(p)).join('');
}

function productCard(p, showScore) {
    const icon = CAT_ICONS[p.category] || '';
    return `<div class="product-card" onclick="openProduct('${p.id}')">
        <div><span class="cat-badge">${icon} ${p.category}</span>${p.is_prescription?'<span class="rx-badge">⚕️ Receita</span>':''}</div>
        <h4>${p.name}</h4>
        <div class="brand">${p.brand}</div>
        <div class="rating">⭐ ${p.avg_rating}</div>
        ${showScore ? `<div class="score-tag">Relevância: ${(showScore*100).toFixed(0)}%</div>` : ''}
        <div class="card-bottom">
            <span class="price">R$ ${p.price.toFixed(2)}</span>
            <button class="btn-add" onclick="event.stopPropagation();addToCart('${p.id}')">+ Carrinho</button>
        </div>
    </div>`;
}

function recCard(r) {
    return `<div class="product-card" onclick="openProduct('${r.product_id}')">
        <div><span class="cat-badge">${CAT_ICONS[r.category]||''} ${r.category}</span></div>
        <h4>${r.name}</h4>
        <div class="brand">${r.brand}</div>
        <div class="rating">⭐ ${r.avg_rating}</div>
        <div class="score-tag">Score: ${(r.score*100).toFixed(0)}%</div>
        <div class="card-bottom">
            <span class="price">R$ ${r.price.toFixed(2)}</span>
            <button class="btn-add" onclick="event.stopPropagation();addToCart('${r.product_id}')">+ Carrinho</button>
        </div>
    </div>`;
}

// ── Product Detail ──
function openProduct(pid) {
    const p = allProducts.find(x => x.id === pid);
    if (!p) return;
    navigate('detail');
    const icon = CAT_ICONS[p.category] || '📦';
    document.getElementById('productDetail').innerHTML = `
        <div class="detail-layout">
            <div class="detail-placeholder">${icon}</div>
            <div class="detail-info">
                <div class="badges">
                    <span class="detail-badge cat-badge">${icon} ${p.category}</span>
                    ${p.is_prescription ? '<span class="detail-badge rx-badge">⚕️ Receita Médica</span>' : ''}
                </div>
                <h2>${p.name}</h2>
                <div class="brand">${p.brand}</div>
                <div class="rating">⭐ ${p.avg_rating} · ${p.review_count || 0} avaliações</div>
                <div class="price">R$ ${p.price.toFixed(2)}</div>
                <div class="qty-controls">
                    <button class="qty-btn" onclick="changeDetailQty(-1)">−</button>
                    <span class="qty-display" id="detailQty">1</span>
                    <button class="qty-btn" onclick="changeDetailQty(1)">+</button>
                </div>
                <button class="btn-add-lg" onclick="addToCart('${p.id}',getDetailQty())">🛒 Adicionar ao Carrinho</button>
            </div>
        </div>`;

    // Co-purchase recs for this product
    loadDetailCopurchase(pid);
    // User recs if user selected
    loadDetailUserRecs(pid);
}

let detailQty = 1;
function changeDetailQty(d) {
    detailQty = Math.max(1, detailQty + d);
    const el = document.getElementById('detailQty');
    if (el) el.textContent = detailQty;
}
function getDetailQty() { return detailQty; }

async function loadDetailCopurchase(pid) {
    try {
        const r = await fetch(`${API}/api/recommendations/cart`, {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({cart_product_ids: [pid], num_recommendations: 8})
        });
        const data = await r.json();
        const sec = document.getElementById('detailCopurchaseSection');
        if (data.recommendations?.length > 0) {
            sec.style.display = '';
            document.getElementById('detailCopurchase').innerHTML = data.recommendations.map(recCard).join('');
        } else { sec.style.display = 'none'; }
    } catch(e) { console.error(e); }
}

async function loadDetailUserRecs(pid) {
    const sec = document.getElementById('detailUserRecsSection');
    if (!currentUser) { sec.style.display = 'none'; return; }
    try {
        const cartIds = cart.map(c => c.product.id);
        const r = await fetch(`${API}/api/recommendations/hybrid`, {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({user_id: currentUser.user_id, cart_product_ids: cartIds, exclude_product_ids: [pid], num_recommendations: 8})
        });
        const data = await r.json();
        if (data.recommendations?.length > 0) {
            sec.style.display = '';
            document.getElementById('detailUserRecs').innerHTML = data.recommendations.map(recCard).join('');
        } else { sec.style.display = 'none'; }
    } catch(e) { console.error(e); }
}

// ── Home Recommendations ──
async function refreshHomeRecs() {
    const sec = document.getElementById('homeRecsSection');
    if (!currentUser) { sec.style.display = 'none'; return; }
    try {
        const cartIds = cart.map(c => c.product.id);
        const r = await fetch(`${API}/api/recommendations/hybrid`, {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({user_id: currentUser.user_id, cart_product_ids: cartIds, num_recommendations: 10})
        });
        const data = await r.json();
        if (data.recommendations?.length > 0) {
            sec.style.display = '';
            document.getElementById('homeRecs').innerHTML = data.recommendations.map(recCard).join('');
        }
    } catch(e) { console.error(e); }
}

// ── Browse Recommendations (products page) ──
async function refreshBrowseRecs() {
    const sec = document.getElementById('browseRecsSection');
    if (!currentUser) { sec.style.display = 'none'; return; }
    try {
        const cartIds = cart.map(c => c.product.id);
        const r = await fetch(`${API}/api/recommendations/hybrid`, {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({user_id: currentUser.user_id, cart_product_ids: cartIds, num_recommendations: 6})
        });
        const data = await r.json();
        if (data.recommendations?.length > 0) {
            sec.style.display = '';
            document.getElementById('browseRecs').innerHTML = data.recommendations.map(recCard).join('');
        }
    } catch(e) { console.error(e); }
}

// ── Cart ──
function addToCart(pid, qty = 1) {
    const existing = cart.find(c => c.product.id === pid);
    if (existing) {
        existing.qty += qty;
    } else {
        const product = allProducts.find(p => p.id === pid);
        if (product) cart.push({product, qty});
    }
    updateCartCount();
    showToast(`✅ Adicionado ao carrinho`);
    // Refresh recs if on a relevant page
    refreshBrowseRecs();
    refreshHomeRecs();
    detailQty = 1;
}

function removeFromCart(pid) {
    cart = cart.filter(c => c.product.id !== pid);
    updateCartCount();
    renderCart();
    refreshBrowseRecs();
    refreshHomeRecs();
}

function changeCartQty(pid, delta) {
    const item = cart.find(c => c.product.id === pid);
    if (!item) return;
    item.qty = Math.max(1, item.qty + delta);
    renderCart();
}

function updateCartCount() {
    const total = cart.reduce((s,c) => s + c.qty, 0);
    document.getElementById('cartCount').textContent = total;
}

function renderCart() {
    const itemsDiv = document.getElementById('cartItems');
    const sidebar = document.getElementById('cartSidebar');
    const recsSection = document.getElementById('cartRecsSection');

    if (cart.length === 0) {
        itemsDiv.innerHTML = `<div class="empty-cart"><p>Seu carrinho está vazio</p><button class="btn-primary" onclick="navigate('products')">Continuar Comprando</button></div>`;
        sidebar.style.display = 'none';
        recsSection.style.display = 'none';
        return;
    }

    sidebar.style.display = '';
    const icon = pid => CAT_ICONS[allProducts.find(p=>p.id===pid)?.category] || '📦';

    itemsDiv.innerHTML = cart.map(c => `
        <div class="cart-item">
            <div class="item-icon">${icon(c.product.id)}</div>
            <div class="item-info">
                <h4>${c.product.name}</h4>
                <div class="brand">${c.product.brand}</div>
            </div>
            <div class="item-qty">
                <button onclick="changeCartQty('${c.product.id}',-1)">−</button>
                <span>${c.qty}</span>
                <button onclick="changeCartQty('${c.product.id}',1)">+</button>
            </div>
            <div class="item-price">R$ ${(c.product.price * c.qty).toFixed(2)}</div>
            <button class="remove-btn" onclick="removeFromCart('${c.product.id}')">✕</button>
        </div>
    `).join('');

    const subtotal = cart.reduce((s,c) => s + c.product.price * c.qty, 0);
    document.getElementById('cartSubtotal').textContent = `R$ ${subtotal.toFixed(2)}`;
    document.getElementById('cartTotal').textContent = `R$ ${subtotal.toFixed(2)}`;

    // Load cart-based recommendations
    loadCartRecs();
}

async function loadCartRecs() {
    const sec = document.getElementById('cartRecsSection');
    if (cart.length === 0) { sec.style.display = 'none'; return; }
    try {
        const body = {
            cart_product_ids: cart.map(c => c.product.id),
            user_id: currentUser?.user_id || null,
            num_recommendations: 8
        };
        const r = await fetch(`${API}/api/recommendations/cart`, {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify(body)
        });
        const data = await r.json();
        if (data.recommendations?.length > 0) {
            sec.style.display = '';
            document.getElementById('cartRecs').innerHTML = data.recommendations.map(recCard).join('');
        } else { sec.style.display = 'none'; }
    } catch(e) { console.error(e); }
}
