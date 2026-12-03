const API_BASE = '/api/auth';
const TOKEN_KEY = 'bf_token';
const USER_KEY  = 'bf_user';

function saveSession(token, user) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}
function clearSession() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}
function getToken() { return localStorage.getItem(TOKEN_KEY); }

function showBanner(el, message, type) {
  el.textContent = message;
  el.className = 'form-banner show ' + type;
}
function hideBanner(el) { el.className = 'form-banner'; }

function setFieldError(inputEl, errorEl, message) {
  if (message) { inputEl.classList.add('invalid'); errorEl.textContent = message; }
  else { inputEl.classList.remove('invalid'); errorEl.textContent = ''; }
}
function isValidEmail(v) { return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v); }

async function postJSON(path, body) {
  const res = await fetch(API_BASE + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { const e = new Error(data.message || 'Request failed.'); e.status = res.status; throw e; }
  return data;
}

/* ---- Signup ---- */
function initSignupForm() {
  const form = document.getElementById('signup-form');
  if (!form) return;
  const banner   = document.getElementById('form-banner');
  const nameInput= document.getElementById('fullName');
  const emailInput=document.getElementById('email');
  const passInput= document.getElementById('password');
  const confInput= document.getElementById('confirmPassword');
  const btn      = document.getElementById('submit-btn');

  form.addEventListener('submit', async e => {
    e.preventDefault(); hideBanner(banner);
    const fullName=nameInput.value.trim(), email=emailInput.value.trim(),
          password=passInput.value, confirm=confInput.value;
    let err=false;
    if (fullName.length<2||fullName.length>60){setFieldError(nameInput,document.getElementById('fullName-error'),'Enter your full name (2–60 chars).');err=true;}
    else setFieldError(nameInput,document.getElementById('fullName-error'),'');
    if (!isValidEmail(email)){setFieldError(emailInput,document.getElementById('email-error'),'Enter a valid email.');err=true;}
    else setFieldError(emailInput,document.getElementById('email-error'),'');
    if (password.length<8||!/\d/.test(password)||!/[A-Za-z]/.test(password)){setFieldError(passInput,document.getElementById('password-error'),'At least 8 chars with a letter and number.');err=true;}
    else setFieldError(passInput,document.getElementById('password-error'),'');
    if (confirm!==password){setFieldError(confInput,document.getElementById('confirmPassword-error'),'Passwords do not match.');err=true;}
    else setFieldError(confInput,document.getElementById('confirmPassword-error'),'');
    if (err) return;
    btn.disabled=true; btn.textContent='Creating account…';
    try {
      const data=await postJSON('/signup',{fullName,email,password});
      saveSession(data.token,data.user);
      showBanner(banner,'Account created. Redirecting…','success');
      setTimeout(()=>{ window.location.href='dashboard.html'; },700);
    } catch(ex){ showBanner(banner,ex.message||'Could not create your account.','error'); btn.disabled=false; btn.textContent='Create account'; }
  });
}

/* ---- Login ---- */
function initLoginForm() {
  const form=document.getElementById('login-form');
  if (!form) return;
  const banner=document.getElementById('form-banner');
  const emailInput=document.getElementById('email');
  const passInput=document.getElementById('password');
  const btn=document.getElementById('submit-btn');

  form.addEventListener('submit', async e => {
    e.preventDefault(); hideBanner(banner);
    const email=emailInput.value.trim(), password=passInput.value;
    let err=false;
    if (!isValidEmail(email)){setFieldError(emailInput,document.getElementById('email-error'),'Enter a valid email.');err=true;}
    else setFieldError(emailInput,document.getElementById('email-error'),'');
    if (!password){setFieldError(passInput,document.getElementById('password-error'),'Enter your password.');err=true;}
    else setFieldError(passInput,document.getElementById('password-error'),'');
    if (err) return;
    btn.disabled=true; btn.textContent='Signing in…';
    try {
      const data=await postJSON('/login',{email,password});
      saveSession(data.token,data.user);
      window.location.href='dashboard.html';
    } catch(ex){ showBanner(banner,ex.message||'Could not sign you in.','error'); btn.disabled=false; btn.textContent='Sign in'; }
  });
}

/* ---- Dashboard ---- */
const STATE_COLORS = ['#4ce0d2','#ff6b6b','#f2b84b','#7c6ff0'];
const STATE_ICONS  = ['🟢','🔴','🟡','🔵'];

async function initDashboard() {
  const nameEl  = document.getElementById('dash-user-name');
  const emailEl = document.getElementById('dash-user-email');
  const logoutBtn=document.getElementById('logout-btn');
  const tableBody=document.getElementById('readings-body');
  if (!nameEl||!logoutBtn) return;

  const token=getToken();
  if (!token){ window.location.href='login.html'; return; }

  try {
    const res=await fetch(API_BASE+'/me',{headers:{Authorization:'Bearer '+token}});
    if (!res.ok) throw new Error('expired');
    const data=await res.json();
    nameEl.textContent=data.user.fullName;
    if (emailEl) emailEl.textContent=data.user.email;
  } catch { clearSession(); window.location.href='login.html'; return; }

  // Load recent readings
  if (tableBody) {
    try {
      const r=await fetch('/api/readings/recent',{headers:{Authorization:'Bearer '+token}});
      const data=await r.json();
      if (data.readings && data.readings.length>0) {
        tableBody.innerHTML = data.readings.map(rd=>{
          const d=new Date(rd.recorded_at);
          const time=d.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
          const color=STATE_COLORS[rd.state_index]||'#edf1f7';
          const icon=STATE_ICONS[rd.state_index]||'⚪';
          return `<tr>
            <td>${time}</td>
            <td style="color:${color}">${icon} ${rd.state_label}</td>
            <td>${rd.hr_bpm||'—'}</td>
            <td>${rd.rmssd_ms ? parseFloat(rd.rmssd_ms).toFixed(1) : '—'}</td>
            <td>${rd.lf_hf_ratio ? parseFloat(rd.lf_hf_ratio).toFixed(2) : '—'}</td>
            <td>${rd.motion_g ? parseFloat(rd.motion_g).toFixed(3) : '—'}</td>
          </tr>`;
        }).join('');
      } else {
        tableBody.innerHTML='<tr><td colspan="6" style="text-align:center;color:var(--mist);">No readings yet — start a session in the device dashboard.</td></tr>';
      }
    } catch { tableBody.innerHTML='<tr><td colspan="6" style="color:var(--coral)">Could not load readings.</td></tr>'; }
  }

  logoutBtn.addEventListener('click',()=>{ clearSession(); window.location.href='login.html'; });
}

document.addEventListener('DOMContentLoaded',()=>{
  initSignupForm();
  initLoginForm();
  initDashboard();
});
