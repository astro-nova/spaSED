/* Accessible, dependency-free UI for model_builder_core.js. */
(function () {
  "use strict";
  const B=window.SpasedBuilder,root=document.getElementById("model-builder");
  if(!root||!B) return;
  let state=B.initialState(),code="",presetEnabled=false;
  const inputErrors=new Map(),openDetails=new Set();
  const esc=x=>String(x).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const descriptions={stellar:"Choose the source of the stellar continuum.",sfh:"Choose how stars formed over time. Available histories follow your stellar model.",attenuation:"Choose the diffuse dust law, then add screens for young stars or the AGN.",emission:"Re-emit the energy absorbed by dust in the infrared.",agn:"Add a disk or a torus. Expand the options for lines and additional AGN emission.",nebular:"Add light from gas ionised by young stars.",igm:"Absorption by intergalactic hydrogen along the line of sight."};
  const text=(key,label,help="",type="text",disabled=false)=>`<label class="mb-field" for="mb-o-${key}"><span>${label}</span><input id="mb-o-${key}" data-option="${key}" type="${type}" ${type==="number"?'step="any"':''} value="${esc(state.options[key])}" ${disabled?'disabled':''}>${help?`<small>${help}</small>`:""}</label>`;
  const check=(key,label,help="",disabled=false)=>`<label class="mb-check" for="mb-o-${key}"><input id="mb-o-${key}" data-option="${key}" type="checkbox" ${state.options[key]?'checked':''} ${disabled?'disabled':''}><span>${label}${help?`<small>${help}</small>`:""}</span></label>`;
  function select(key,label,items,help="",disabled=false) {
    return `<label class="mb-field" for="mb-o-${key}"><span>${label}</span><select id="mb-o-${key}" data-option="${key}" ${disabled?'disabled':''}>${items.map(([v,l,off])=>`<option value="${v}" ${state.options[key]===v?'selected':''} ${off?'disabled':''}>${l}${off?' · off':''}</option>`).join("")}</select>${help?`<small>${help}</small>`:""}</label>`;
  }
  const area=(key,label,help)=>`<label class="mb-field mb-wide" for="mb-o-${key}"><span>${label}</span><textarea id="mb-o-${key}" data-option="${key}" rows="3" spellcheck="false">${esc(state.options[key])}</textarea><small>${help}</small></label>`;
  function finer(section) {
    const c=state.selected,o=state.options;
    if(section==="stellar") return text("resolution","Maximum resolving power","500 is recommended for broadband photometry.","number")+(c.stellar==="ssp"?
      text("table","SSP / bin table path","Optional. Empty uses the spaSED data registry.")+select("zinterp","Metallicity interpolation",[["reference","Reference interpolation"],["mdf","Metallicity distribution"]])+text("tesc","Young-star threshold (yr)","Must match a supplied bin table.","number")+text("n_t","Integration samples","Constructor setting, not a fitted parameter.","number")+check("autoBuild","Build missing FSPS tables","Runs locally when you execute the exported code; requires python-fsps."):
      text("modelDir","Emulator weights directory","Required local path, e.g. /data/speculator.")+check("youngSplit","Split young and old stars","Required for a young-star dust screen.",["young","both"].includes(o.screens))+'<p class="mb-wide mb-muted">Uses the stock intrinsic emulator; its SFH is fixed to seven continuity bins. Dust and AGN are added separately.</p>');
    if(section==="sfh") {
      if(!["continuity","dirichlet","binned"].includes(c.sfh)) return '<p class="mb-wide mb-muted">This history has no additional constructor options. Its physical parameters are editable below.</p>';
      return text("nbins","Number of age bins","Vector parameters have one fewer entry than the bin count.","number",c.stellar==="emulator")+
        (c.stellar==="ssp"&&c.sfh!=="binned"?select("binBasis","Spectral basis",[["bins","Exact FSPS bin tables (fixed redshift)"],["ssp","SSP grid with moving age bins"]]):"")+
        (c.sfh==="binned"?select("binMode","Bin weights",[["continuity","Continuity"],["dirichlet","Dirichlet"]]):"")+'<p class="mb-wide mb-muted">Age bins follow redshift. Custom edges and callable histories can be supplied in the exported Python.</p>';
    }
    if(section==="attenuation") {
      const p=B.presets[state.preset];
      return select("screens","Extra dust screens",[["none","Neither"],["young","Young stars"],["agn","AGN"],["both","Young stars + AGN"]].map(([v,l])=>[v,l,p&&!p.screens.includes(v)]),"The diffuse screen always remains. Neither removes both extra screens.")+
        (["young","both"].includes(o.screens)?select("birth","Birth-cloud optical depth",[["ratio","Ratio × diffuse optical depth"],["dust1","Independent dust1"]]):"")+
        check("lineScale","Separate line attenuation factor")+check("unobscured","Unobscured fraction of diffuse light")+
        '<p class="mb-wide mb-muted">Screen optical depths, slopes, and curve-shape parameters appear in the parameter section.</p>';
    }
    if(section==="emission") {
      let html=["dl07","two","table"].includes(c.emission)?text("dustTable","Dust table path",c.emission==="table"?"Required local table path.":"Optional; empty uses the bundled table."):"";
      if(c.emission==="table") html+=area("dustAxes","Table axes (JSON)",'Replace the example with the axes in your table, in table order: axis (table key), name (parameter), min, max, init.');
      if(["mbb","casey"].includes(c.emission)) html+=text("lambda0","Opacity wavelength (μm)","Blank: optically thin. Casey's general-opacity convention uses 200 μm.","number");
      if(["mbb","casey","table"].includes(c.emission)) html+=select("energy","Absorbed energy",[["L_absorbed","All absorbed light"],["L_absorbed_birth","Birth clouds"],["L_absorbed_diffuse","Diffuse dust"],["L_absorbed_agn","AGN screen"]])+check("selfAbsorption","Dust self-absorption");
      if(!["dl07","table"].includes(c.emission)) html+=text("lamMin","Minimum IR wavelength (Å)","Lower edge of the emission spectrum.","number");
      return html;
    }
    if(section==="agn") {
      const disk=c.agn!=="torus";
      let html=disk?select("diskNorm","Disk normalization",[["galaxy_5500","Relative to stars at 5500 Å"],["absolute","Absolute luminosity"]])+(o.diskNorm==="galaxy_5500"?select("amplitude","Relative amplitude",[["log","Logarithmic"],["linear","Linear"]]):""):"";
      if(c.agn==="broken_powerlaw") html+=text("breakWave","Break wavelength (Å)","","number");
      html+=select("torus","Torus emission",[["none","None",!disk],["nenkova","Nenkova"],["table","Template table (e.g. SKIRTOR)"]]);
      if(o.torus!=="none") html+=select("torusNorm","Torus normalization",[["fagn","Relative to stellar bolometric light"],["disk","Relative to AGN disk",!disk],["absolute","Absolute luminosity"]]);
      if(o.torus==="table") html+=text("torusTable","Torus table path","Required local table path.")+area("torusAxes","Torus table axes (JSON)","Replace the illustrative axes with your table's axes, with axis, name, min, max, init.");
      if(disk) {
        html+=check("narrow","Narrow emission lines")+check("broad","Broad emission lines")+check("balmer","Balmer continuum")+check("feii","Fe II template");
        if(o.narrow) html+=select("narrowNorm","Narrow-line normalization",[["disk","Relative to disk"],["mass","Per stellar mass"],["absolute","Absolute line luminosity"]]);
        if(o.broad) html+=select("broadNorm","Broad-line normalization",[["disk","Relative to disk"],["absolute","Absolute line luminosity"]])+check("baldwin","Baldwin effect");
        if(o.balmer) html+=text("balmerTemp","Balmer electron temperature (K)","","number")+text("balmerTau","Balmer edge optical depth","","number");
        if(o.feii) html+=text("feiiTable","Fe II table path","Required. Shares agn_blr_fwhm with broad lines when both are selected.");
      }
      return html;
    }
    if(section==="nebular") return check("tieGas","Tie gas metallicity to stellar metallicity","gas_logz = logzsol; the tied parameter is omitted from the free vector.")+select("nebularSource","Nebular tables",[["auto","Resolve / build matching FSPS tables"],["shipped","Bundled tables"],["custom","Local table paths"]],"Use tables matching the stellar population synthesis setup.")+(o.nebularSource==="custom"?(["lines","both"].includes(c.nebular)?text("nebLines","Line table path"):"")+(["continuum","both"].includes(c.nebular)?text("nebCont","Continuum table path"):""):"");
    return '<p class="mb-wide mb-muted">Madau (1995) uses the shared redshift. Adjust igm_factor in the parameter section.</p>';
  }
  function renderParameters() {
    return B.parameters(state).map(g=>`<details class="mb-param-group" id="mb-group-${g.id}" open><summary>${esc(g.label)} <span>${g.rows.length} parameter${g.rows.length===1?'':'s'}</span></summary><div class="mb-group-body"><a class="mb-reference" href="${g.doc}.html">Defaults and physics ↗</a>${g.rows.map(p=>{
      const id=`mb-p-${p.name}`;
      return `<div class="mb-param" data-param="${p.name}"><div class="mb-param-name"><code>${p.name}</code>${p.n>1?`<span class="mb-badge">${p.n} values</span>`:''}${p.note?`<small>${esc(p.note)}</small>`:''}</div><div class="mb-param-controls">
      <label for="${id}-fixed" class="mb-check"><input id="${id}-fixed" data-param="${p.name}" data-field="fixed" type="checkbox" ${p.fixed?'checked':''} ${p.fixedOnly?'disabled':''}><span>Fixed</span></label>
      <label for="${id}-spatial" class="mb-check"><input id="${id}-spatial" data-param="${p.name}" data-field="spatial" type="checkbox" ${p.spatial?'checked':''} ${p.sharedOnly?'disabled':''}><span>Spatial</span></label>
      <label class="mb-field" for="${id}-init"><span>Initial value</span><input id="${id}-init" data-param="${p.name}" data-field="init" value="${esc(typeof p.init==='string'?p.init:JSON.stringify(p.init))}" spellcheck="false"></label>
      <label class="mb-field" for="${id}-prior"><span>Prior${p.fixed?' (inactive)':''}</span><select id="${id}-prior" data-param="${p.name}" data-field="prior" ${p.fixed?'disabled':''}>${Object.keys(B.priorDefaults).map(t=>`<option ${p.prior.type===t?'selected':''}>${t}</option>`).join('')}</select></label>
      <label class="mb-field mb-prior-args" for="${id}-args"><span>Prior arguments (JSON)</span><input id="${id}-args" data-param="${p.name}" data-field="args" value="${esc(p.argsText??JSON.stringify(p.prior.args))}" ${p.fixed||p.prior.type==='None'?'disabled':''} spellcheck="false"></label>
      </div></div>`;
    }).join('')}</div></details>`).join('');
  }
  function render() {
    const active=document.activeElement?.id;
    root.querySelectorAll('details').forEach(d=>{if(d.open)openDetails.add(d.id);else openDetails.delete(d.id);});
    const hadDOM=!!root.querySelector('.mb-hero');
    root.innerHTML=`<div class="mb-hero"><span class="mb-eyebrow">YOUR PHYSICS → YOUR MODEL</span><p>A model, one choice at a time.</p><div class="mb-hero-bottom"><span>7 steps · editable defaults · Python export</span><a href="#mb-parameters">Parameters ↓</a><a href="#mb-output">Constructor ↓</a></div></div>
    <section class="mb-preset"><div class="mb-preset-heading"><label class="mb-check"><input type="checkbox" id="mb-use-preset" ${presetEnabled?'checked':''}><strong>Use a preset</strong></label><span class="mb-badge">Experimental</span></div><p>Try a restricted set of choices inspired by another code. These are illustrative test rules, not exact implementations or verified compatibility.</p><div class="mb-choices" aria-label="Experimental preset">${Object.entries(B.presets).map(([id,p])=>`<button type="button" data-preset="${id}" ${!presetEnabled?'disabled':''} aria-pressed="${state.preset===id}">${p.label}</button>`).join('')}</div>${presetEnabled?`<p class="mb-muted">${state.preset==='custom'?'Choose a preset above.':`${B.presets[state.preset].label} test rules are active. Uncheck “Use a preset” to unlock all choices. ${state.preset==='densebasis'?'Flexible bins are a stand-in, not the densebasis SFH algorithm.':''}`}</p>`:''}</section>
    <div id="mb-announcement" class="mb-announcement" role="status" aria-live="polite"></div>
    <div class="mb-steps">${Object.entries(B.choices).map(([section,items],i)=>`<section class="mb-step" aria-labelledby="mb-heading-${section}"><div class="mb-step-head"><span class="mb-number">${String(i+1).padStart(2,'0')}</span><div><h2 id="mb-heading-${section}">${B.titles[section]}</h2><p>${descriptions[section]}</p></div></div><div class="mb-choices" role="group" aria-label="${B.titles[section]}">${items.map(([id,label,desc])=>{const why=B.reason(state,section,id);return `<span class="mb-choice-wrap" title="${esc(why||desc||label)}"><button id="mb-choice-${section}-${id}" type="button" data-section="${section}" data-choice="${id}" aria-pressed="${state.selected[section]===id}" ${why?'disabled':''} ${why?`aria-describedby="mb-off-${section}-${id}"`:''}>${label}${why?'<span class="mb-off">off</span>':''}</button>${why?`<span class="mb-sr" id="mb-off-${section}-${id}">${esc(why)}</span>`:''}</span>`;}).join('')}</div>${state.selected[section]!=='none'?`<details class="mb-finer" id="mb-finer-${section}"><summary>Finer options <span>Constructor settings</span></summary><div class="mb-options">${finer(section)}</div></details>`:section==='nebular'&&state.selected.stellar==='emulator'?`<p class="mb-muted">The emulator's young-star split still uses gas parameters.</p><div class="mb-options">${check('tieGas','Tie gas metallicity to stellar metallicity')}</div>`:''}</section>`).join('')}</div>
    <section id="mb-parameters" class="mb-section"><span class="mb-eyebrow">MAKE IT YOURS</span><h2>Parameters</h2><p>Defaults follow the component guides. Uncheck <strong>Fixed</strong> to fit a parameter; check <strong>Spatial</strong> for one value per pixel. Priors marked illustrative in the guides remain illustrative here. A scalar initial value is broadcast across pixels.</p><div class="mb-note"><strong>Working with maps or spatial priors?</strong><p>Add spatial initial maps and GMRF or radial AGN priors directly in the exported Python. Replace a spatial parameter’s <code>init</code> with your map; a scalar here is only a starting point.</p><a href="../initialization/starting_values.html">Spatial initial values ↗</a> · <a href="../spatial_priors/index.html">Spatial priors ↗</a></div>${state.options.tieGas&&(state.selected.nebular!=='none'||(state.selected.stellar==='emulator'))?'<p class="mb-tie"><code>gas_logz → logzsol</code> · Tied across components; no separate parameter entry.</p>':''}${renderParameters()}</section>
    <section id="mb-output" class="mb-section"><span class="mb-eyebrow">READY FOR YOUR NOTEBOOK</span><h2>Your constructor</h2><p>The export builds the spectral model and scene configuration, then obtains <code>theta</code> in the library’s parameter order. Pass your existing <code>PixelGrid</code> to <code>build_model(grid)</code>.</p><div id="mb-count" class="mb-count"></div><div id="mb-errors" role="status" aria-live="polite"></div><div class="mb-code-toolbar"><span>model.py</span><div><button type="button" id="mb-copy">Copy code</button><button type="button" id="mb-download">Download .py</button></div></div><pre class="mb-code" tabindex="0" aria-label="Generated Python constructor"><code id="mb-code"></code></pre><p id="mb-copy-status" role="status" aria-live="polite"></p></section>`;
    if(hadDOM) root.querySelectorAll('details').forEach(d=>{if(d.classList.contains('mb-finer'))d.open=openDetails.has(d.id);else if(openDetails.has(d.id))d.open=true;});
    updateOutput();
    if(active) document.getElementById(active)?.focus({preventScroll:true});
  }
  function updateOutput() {
    let result;
    try{result=B.generate(state);}catch(e){result={errors:[e.message],code:''};}
    const errors=result.errors;
    code=errors.length?'':result.code;
    document.getElementById('mb-code').textContent=code||'# Complete the highlighted settings to generate your constructor.';
    document.getElementById('mb-errors').innerHTML=errors.length?`<div class="mb-errors"><strong>Check these settings</strong><ul>${[...new Set(errors)].map(e=>`<li>${esc(e)}</li>`).join('')}</ul></div>`:'';
    document.getElementById('mb-copy').disabled=document.getElementById('mb-download').disabled=!code;
    const rows=B.parameters(state).flatMap(g=>g.rows),shared=rows.filter(p=>!p.fixed&&!p.spatial).reduce((n,p)=>n+p.n,0),spatial=rows.filter(p=>!p.fixed&&p.spatial).reduce((n,p)=>n+p.n,0);
    document.getElementById('mb-count').textContent=`Free vector size: ${shared} shared + ${spatial} × number of model pixels. ${rows.filter(p=>p.fixed).length} fixed parameters.`;
  }
  function announce(message) {document.getElementById('mb-announcement').textContent=message;}
  root.addEventListener('click',async e=>{
    const b=e.target.closest('button');if(!b||b.disabled)return;
    if(b.dataset.choice){
      const section=b.dataset.section,id=b.dataset.choice;
      state.selected[section]=id;
      if(section==='attenuation') state.options.screens=id==='kc13'||id==='power_law'?'young':'none';
      if(section==='emission'&&id==='casey')state.options.lambda0=200;
      else if(section==='emission'&&id==='mbb')state.options.lambda0='';
      const changes=B.reconcile(state);render();announce(changes.join(' '));
    }else if(b.dataset.preset){B.setPreset(state,b.dataset.preset);render();announce('Preset applied. Choices outside its experimental rules are off.');}
    else if(b.id==='mb-copy'){
      try{await navigator.clipboard.writeText(code);document.getElementById('mb-copy-status').textContent='Copied to clipboard.';}
      catch(_){const range=document.createRange();range.selectNodeContents(document.getElementById('mb-code'));const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);document.getElementById('mb-copy-status').textContent='Code selected. Press Ctrl+C (or ⌘C) to copy.';}
    }else if(b.id==='mb-download'){
      const url=URL.createObjectURL(new Blob([code],{type:'text/x-python;charset=utf-8'})),a=document.createElement('a');a.href=url;a.download='spased_model.py';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    }
  });
  function editParameter(el) {
    const name=el.dataset.param,field=el.dataset.field;
    const current=B.parameters(state).flatMap(g=>g.rows).find(p=>p.name===name);if(!current)return;
    const p=state.params[name]=B.clone(current);inputErrors.delete(el.id);el.removeAttribute('aria-invalid');
    if(field==='init')p.init=el.value;
    else if(field==='fixed'||field==='spatial')p[field]=el.checked;
    else if(field==='prior'){p.prior={type:el.value,args:B.clone(B.priorDefaults[el.value])};delete p.argsText;}
    else if(field==='args'){
      p.argsText=el.value;
      try{const a=JSON.parse(el.value);if(!a||Array.isArray(a)||typeof a!=='object')throw Error();p.prior.args=a;}
      catch(_){inputErrors.set(el.id,`${name}: prior arguments must be a JSON object.`);el.setAttribute('aria-invalid','true');}
    }
  }
  root.addEventListener('input',e=>{
    const el=e.target;
    if(el.dataset.param&&['init','args'].includes(el.dataset.field)){editParameter(el);updateOutput();}
  });
  root.addEventListener('change',e=>{
    const el=e.target;
    if(el.id==='mb-use-preset'){presetEnabled=el.checked;if(!presetEnabled)B.setPreset(state,'custom');render();return;}
    if(el.dataset.option){state.options[el.dataset.option]=el.type==='checkbox'?el.checked:el.type==='number'&&el.value!==''?Number(el.value):el.value;const changes=B.reconcile(state);render();announce(changes.join(' '));}
    else if(el.dataset.param){editParameter(el);render();}
  });
  render();
})();
