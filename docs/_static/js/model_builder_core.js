/* Browser-only model configuration. Defaults are from docs/guide/spectral.
 * Preset restrictions are illustrative UI fixtures, NOT compatibility claims.
 * No evaluation of user-supplied JavaScript or Python. */
(function (root) {
  "use strict";
  const clone = x => JSON.parse(JSON.stringify(x));
  const choices = {
    stellar: [["ssp", "SSP grid", "Exact FSPS stellar populations"], ["emulator", "Emulator", "Intrinsic Speculator continuum"]],
    sfh: [["delayed", "Delayed τ"], ["exponential", "Exponential"], ["constant", "Constant"], ["burst", "Burst"], ["continuity", "Continuity bins"], ["dirichlet", "Dirichlet bins"], ["binned", "Flexible bins"], ["double", "Double power law"], ["lognormal", "Log-normal"]],
    attenuation: [["none", "None"], ["calzetti", "Calzetti"], ["kc13", "Kriek & Conroy"], ["power_law", "Power law"], ["salim18", "Salim"], ["noll09", "Noll"], ["reddy", "Reddy"], ["ccm89", "CCM89"], ["f99", "Fitzpatrick"], ["g03_smc", "SMC"], ["g03_lmc", "LMC"]],
    emission: [["none", "None"], ["dl07", "Draine & Li"], ["mbb", "Modified blackbody"], ["casey", "Casey 2012"], ["two", "Two-component dust"], ["table", "Template table"]],
    agn: [["none", "None"], ["temple21", "Temple disk"], ["powerlaw", "Power-law disk"], ["broken_powerlaw", "Broken power law"], ["torus", "Torus only"]],
    nebular: [["none", "None"], ["both", "Lines + continuum"], ["lines", "Lines"], ["continuum", "Continuum"]],
    igm: [["none", "None"], ["madau", "Madau 1995"]]
  };
  const titles = {stellar:"Stellar model", sfh:"Star formation history", attenuation:"Dust attenuation", emission:"Dust emission", agn:"AGN", nebular:"Nebular emission", igm:"IGM absorption"};
  const presets = {
    prospector: {label:"Prospector", allow:{sfh:["continuity"], attenuation:["none","kc13"], emission:["none","dl07"], agn:["none","torus"]}, screens:["young","both"], defaults:{sfh:"continuity",attenuation:"kc13",emission:"dl07",agn:"torus",nebular:"both",igm:"madau"}},
    cigale: {label:"CIGALE", allow:{stellar:["ssp"],sfh:["delayed","exponential","double"],attenuation:["none","calzetti","noll09"],emission:["none","dl07","casey"],agn:["none","torus","temple21"]}, screens:["none","young"],defaults:{sfh:"delayed",attenuation:"noll09",emission:"casey",agn:"none",nebular:"both",igm:"madau"}},
    bagpipes: {label:"Bagpipes",allow:{stellar:["ssp"],sfh:["delayed","exponential","constant","burst","double","lognormal"],attenuation:["none","calzetti","salim18","power_law"],emission:["none","dl07"],agn:["none","powerlaw"]},screens:["none","young"],defaults:{sfh:"double",attenuation:"calzetti",emission:"none",agn:"none",nebular:"both",igm:"madau"}},
    densebasis: {label:"densebasis",allow:{stellar:["ssp"],sfh:["binned"],attenuation:["none","calzetti"],emission:["none"],agn:["none"],nebular:["none","both"]},screens:["none"],defaults:{sfh:"binned",attenuation:"calzetti",emission:"none",agn:"none",nebular:"both",igm:"madau"}}
  };
  function initialState() {return {preset:"custom",selected:{stellar:"ssp",sfh:"delayed",attenuation:"calzetti",emission:"none",agn:"none",nebular:"both",igm:"madau"},options:{
    resolution:500,table:"",zinterp:"reference",tesc:1e7,n_t:3000,autoBuild:true,modelDir:"",youngSplit:true,nbins:7,binMode:"continuity",binBasis:"bins",
    screens:"none",birth:"ratio",lineScale:false,unobscured:false,energy:"L_absorbed",selfAbsorption:false,lambda0:"",lamMin:10000,dustTable:"",dustAxes:'[{"axis":"alpha","name":"duste_alpha","min":1,"max":3,"init":2}]',
    diskNorm:"galaxy_5500",amplitude:"log",breakWave:5000,torus:"none",torusNorm:"fagn",torusTable:"",torusAxes:'[{"axis":"tau97","name":"agn_tau97","min":3,"max":11,"init":7},{"axis":"incl","name":"agn_incl","min":0,"max":90,"init":45}]',
    narrow:false,narrowNorm:"disk",broad:false,broadNorm:"disk",baldwin:false,balmer:false,balmerTemp:15000,balmerTau:1,feii:false,feiiTable:"",tieGas:true,nebularSource:"auto",nebLines:"",nebCont:""
  },params:{}};}
  function reason(s,section,id) {
    const p=presets[s.preset];
    if(p?.allow[section] && !p.allow[section].includes(id)) return `Off in the experimental ${p.label} preset.`;
    if(section==="sfh" && s.selected.stellar==="emulator" && id!=="continuity") return "The stock emulator uses a seven-bin continuity SFH.";
    if(section==="emission" && id!=="none" && s.selected.attenuation==="none") return "Select dust attenuation to provide absorbed energy.";
    if(section==="emission" && id==="two" && !["young","both"].includes(s.options.screens)) return "Two-component dust needs a young-star birth-cloud screen.";
    return "";
  }
  function reconcile(s) {
    const changes=[],p=presets[s.preset];
    if(p && !p.screens.includes(s.options.screens)) s.options.screens=p.screens[0];
    for(const section of Object.keys(choices)) if(reason(s,section,s.selected[section])) {
      s.selected[section]=choices[section].find(([id])=>!reason(s,section,id))[0];
      changes.push(`${titles[section]} changed to ${s.selected[section]}.`);
    }
    if(s.selected.stellar==="emulator") s.options.nbins=7;
    if(s.selected.agn==="torus" && s.options.torus==="none") s.options.torus="nenkova";
    if(["none","torus"].includes(s.selected.agn)) {
      if(s.options.torusNorm==="disk") s.options.torusNorm="fagn";
      s.options.narrow=s.options.broad=s.options.balmer=s.options.feii=false;
    }
    if(s.selected.stellar==="emulator" && ["young","both"].includes(s.options.screens)) s.options.youngSplit=true;
    return changes;
  }
  function setPreset(s,id) {
    s.preset=id;
    if(presets[id]) {
      s.selected={...s.selected,stellar:"ssp",...presets[id].defaults};
      s.options.screens=presets[id].screens[0]; s.options.nbins=7;
      s.options.torus=s.selected.agn==="torus"?"nenkova":"none";
    }
    return reconcile(s);
  }
  // Same flat-LCDM constants as spectral/cosmology.py, in Gyr.
  const age=z=>2/(3*Math.sqrt(1-0.2865))*(977.792221/69.32)*Math.asinh(Math.sqrt((1-0.2865)/0.2865)*(1+z)**-1.5);
  const prior=(type,args)=>({type,args}),top=(mini,maxi)=>prior("TopHat",{mini,maxi});
  function parameter(name,init,distribution,spatial=false,fixed=false,extra={}) {return {name,init,prior:distribution||prior("None",{}),spatial,fixed,n:1,...extra};}
  function axes(text) {
    const a=JSON.parse(text),names=new Set();
    if(!Array.isArray(a)||!a.length||a.length>20) throw Error("Enter a nonempty JSON array of up to 20 table axes.");
    for(const x of a) {
      if(!/^[A-Za-z_][A-Za-z0-9_]*$/.test(x.axis)||!/^[A-Za-z_][A-Za-z0-9_]*$/.test(x.name)||names.has(x.name)||names.has("axis:"+x.axis)) throw Error("Table axes need unique parameter names.");
      if(![x.min,x.max,x.init].every(Number.isFinite)||x.min>=x.max||x.init<x.min||x.init>x.max) throw Error("Each axis needs min < max and init within the range.");
      names.add(x.name);names.add("axis:"+x.axis);
    }
    return a;
  }
  function catalog(s) {
    const c=s.selected,o=s.options,groups=[];
    const add=(id,label,doc,rows)=>groups.push({id,label,doc,rows});
    const bins=["continuity","dirichlet"].includes(c.sfh)&&c.stellar==="ssp"&&o.binBasis==="bins";
    const zp=s.params.zred,z=Number(zp?.init??1.2),zMax=zp&&!zp.fixed?Number(zp.prior.args.maxi??z):z,t=age(Math.max(0,zMax));
    add("stellar","Stellar population",c.stellar==="ssp"?"ssp/index":"emulator/index",[
      parameter("logmass",6,top(4,12),true,false,{note:"Per pixel; replace with an image-based initial map in Python."}),
      parameter("logzsol",-0.5,top(-1.98,0.19),true),
      parameter("zred",1.2,top(0.01,c.stellar==="emulator"?10:15),false,true,{sharedOnly:true,fixedOnly:bins,note:bins?"Fixed: this bin table belongs to one redshift.":"Shared redshift; age priors use its upper bound when fitted."})]);
    if(c.stellar==="ssp"&&o.zinterp==="mdf") groups[0].rows.push(parameter("logzsol_sigma",0.2,top(0.01,1),false,true,{note:"Illustrative width prior; adapt to your metallicity grid."}));
    let rows=[];
    if(["continuity","dirichlet","binned"].includes(c.sfh)) {
      const dir=c.sfh==="dirichlet"||(c.sfh==="binned"&&o.binMode==="dirichlet"),n=Math.max(1,Math.min(29,Math.floor(Number(o.nbins))-1||6));
      rows=[dir?parameter("z_fraction",Array(n).fill(0.5),prior("Beta",{alpha:Array.from({length:n},(_,i)=>n-i),beta:1,mini:0,maxi:1}),true,false,{n}):parameter("logsfr_ratios",Array(n).fill(0),top(-5,5),true,false,{n})];
    } else if(["delayed","exponential","constant"].includes(c.sfh)) {
      rows=[parameter("tage",Number((0.5*t).toPrecision(6)),top(0.1,Number(t.toPrecision(6))),true,c.sfh==="constant")];
      if(c.sfh!=="constant") rows.push(parameter("tau",1,top(0.1,10),true));
    } else if(c.sfh==="burst") rows=[parameter("burst_logage",Math.min(9,Math.log10(t*1e9)-0.1),top(6,Math.log10(t*1e9)),true)];
    else if(c.sfh==="double") rows=[parameter("dpl_tau",Number((0.5*t).toPrecision(6)),top(0.1,Number(t.toPrecision(6))),true),...["dpl_alpha","dpl_beta"].map(n=>parameter(n,2,prior("LogUniform",{mini:0.01,maxi:1000})))];
    else rows=[parameter("lognorm_t0",Math.log(0.5*t),top(-2.3,Math.log(t)),true),parameter("lognorm_tau",0.5,top(0.1,2))];
    add("sfh","Star formation history",`ssp/${{delayed:"delayed_tau",double:"double_power_law"}[c.sfh]||c.sfh}`,rows);
    if(c.attenuation!=="none") {
      rows=[parameter("dust2",0.3,top(0,4),true)];
      if(["young","both"].includes(o.screens)) rows.push(o.birth==="ratio"?parameter("dust_ratio",1,prior("ClippedNormal",{mean:1,sigma:0.3,mini:0,maxi:2}),false,true):parameter("dust1",0.3,top(0,4),true),parameter("dust1_index",-1,null,false,true));
      if(["agn","both"].includes(o.screens)) rows.push(parameter("dust4",0.5,top(0,4),false,true),parameter("dust4_index",-0.8,null,false,true));
      if(o.lineScale) rows.push(parameter("line_tau_scale",1,top(0.5,3)));
      if(o.unobscured) rows.push(parameter("f_unobscured",0.1,top(0,1),true));
      add("screens","Dust screens","dust_attenuation/screens",rows);
      rows=[];
      if(["kc13","power_law","salim18","noll09"].includes(c.attenuation)) rows.push(parameter("dust_index",c.attenuation==="power_law"?-0.7:-0.3,c.attenuation==="power_law"?top(-1.5,0):top(-1,0.4)));
      if(["salim18","noll09","ccm89"].includes(c.attenuation)) rows.push(parameter("dust_bump",1,top(0,c.attenuation==="ccm89"?2:4),false,c.attenuation==="ccm89"));
      if(["ccm89","f99"].includes(c.attenuation)) rows.push(parameter("dust_R_V",3.1,top(2,6),false,true));
      if(c.attenuation==="noll09") rows.push(parameter("dust_lam0",2175,top(2100,2250),false,true),parameter("dust_fwhm",350,top(200,600),false,true));
      if (rows.length) {
        const curvePage = c.attenuation.startsWith("g03") ? "g03" : c.attenuation;
        add("attenuation","Diffuse curve shape",`dust_attenuation/${curvePage}`,rows);
      }
    }
    if(c.emission!=="none") {
      if(c.emission==="dl07") rows=[parameter("duste_umin",1,top(0.1,25),false,true),parameter("duste_qpah",2,top(0.47,4.58),false,true),parameter("duste_gamma",0.01,top(0,1),false,true)];
      else if(["mbb","casey"].includes(c.emission)) {
        rows=[parameter("dust_temp",35,top(15,80)),parameter("dust_beta",1.6,top(1,2.5),false,true)];
        if(c.emission==="casey") rows.push(parameter("alpha_mir",2,top(1,4),false,true));
      } else if(c.emission==="two") rows=[parameter("bc_xi_pah",0.1,top(0,1),false,true),parameter("bc_xi_mir",0.2,top(0,1),false,true),parameter("bc_temp_warm",45,top(30,60)),parameter("ism_xi_cold",0.7,top(0.5,1)),parameter("ism_temp_cold",20,top(15,25))];
      else {try {rows=axes(o.dustAxes).map(a=>parameter(a.name,a.init,top(a.min,a.max)));}catch(_){rows=[];}}
      add("emission","Dust emission",`dust_emission/${{mbb:"modified_blackbody",casey:"casey12",two:"two_component",table:"nd_template"}[c.emission]||c.emission}`,rows);
    }
    if(!["none","torus"].includes(c.agn)) {
      rows=[o.diskNorm==="absolute"?parameter("log_lagn_5500",7.5,top(3,12),true,false,{note:"Illustrative luminosity; replace with a nuclear initial map."}):o.amplitude==="log"?parameter("log_fagn_bbb",-2,top(-5,1),true):parameter("fagn_bbb",0.01,top(0,3),true)];
      if(c.agn==="powerlaw") rows.push(parameter("agn_alpha_nu",-0.44,top(-1.5,0.5),false,true));
      if(c.agn==="broken_powerlaw") rows.push(...["agn_alpha_lam_blue","agn_alpha_lam_red"].map(n=>parameter(n,-1.5,top(-3,0),false,true)));
      add("agn","AGN disk",`agn/${{temple21:"disk_temple21",powerlaw:"disk_powerlaw",broken_powerlaw:"disk_broken_powerlaw"}[c.agn]}`,rows);
      if(o.narrow) add("narrow","AGN narrow lines","agn/narrow_lines",[o.narrowNorm==="disk"?parameter("log_hbeta_to_l5500",-2.5,top(-4,-1),false,true):o.narrowNorm==="mass"?parameter("agn_elum",0.01,top(0,0.1),true):parameter("log_lhbeta_agn",0,null,true,true)]);
      if(o.broad) {
        rows=[o.broadNorm==="disk"?parameter("log_lhbeta_broad_to_l5500",-2,top(-3,-1)):parameter("log_lhbeta_broad",0,null,true,true),parameter("agn_blr_fwhm",4000,top(1000,10000),false,true)];
        if(o.baldwin) rows.push(parameter("agn_baldwin_beta",0.2,null,false,true));
        add("broad","AGN broad lines","agn/broad_lines",rows);
      }
      if(o.balmer) add("balmer","AGN Balmer continuum","agn/balmer_continuum",[parameter("log_balmer_to_l5500",-0.5,top(-1.5,0.5))]);
      if(o.feii) add("feii","AGN Fe II","agn/feii",[parameter("log_lfeii_to_l5500",-1,top(-2,0)),...(!o.broad?[parameter("agn_blr_fwhm",4000,top(1000,10000),false,true)]:[])]);
    }
    if(c.agn!=="none"&&o.torus!=="none") {
      rows=[o.torusNorm==="fagn"?parameter("fagn",0.01,top(0,3),true):o.torusNorm==="disk"?parameter("agn_cf",0.5,top(0,1)):parameter("log_ltorus",0,null,true,true)];
      if(o.torus==="nenkova") rows.push(parameter("agn_tau",20,top(5,150),false,true));
      else {try{rows.push(...axes(o.torusAxes).map(a=>parameter(a.name,a.init,top(a.min,a.max))));}catch(_){}}
      add("torus","AGN torus",`agn/${o.torus==="nenkova"?"torus_nenkova":"torus_table"}`,rows);
    }
    if(c.nebular!=="none"||c.stellar==="emulator") {
      rows=c.nebular!=="none"||o.youngSplit?[parameter("gas_logu",-2,top(-4,-1),false,true)]:[];
      if(!o.tieGas) rows.unshift(parameter("gas_logz",-0.5,top(-1.98,0.2),true));
      add("nebular","Gas / nebular emission","nebular/lines",rows);
    }
    if(c.igm!=="none") add("igm","IGM absorption","igm/madau95",[parameter("igm_factor",1,null,false,true)]);
    return groups;
  }
  function parameters(s) {return catalog(s).map(g=>({...g,rows:g.rows.map(p=>{
    const saved=s.params[p.name],row=saved&&saved.n===p.n?{...p,...clone(saved)}:p;
    if(p.sharedOnly) row.spatial=false;
    if(p.fixedOnly) row.fixed=true;
    return {...row,sharedOnly:p.sharedOnly,fixedOnly:p.fixedOnly};
  })}));}
  function values(text,n=1) {
    const x=typeof text==="string"?JSON.parse(text):text;
    if(typeof x==="number"&&Number.isFinite(x)) return n===1?x:Array(n).fill(x);
    if(Array.isArray(x)&&x.length===n&&x.every(v=>typeof v==="number"&&Number.isFinite(v))) return x;
    throw Error(`Use a finite number${n>1?` or an array of ${n} numbers`:""}.`);
  }
  const priorDefaults={None:{},TopHat:{mini:0,maxi:1},Normal:{mean:0,sigma:1},ClippedNormal:{mean:0,sigma:1,mini:-3,maxi:3},LogUniform:{mini:0.01,maxi:10},LogNormal:{mode:1,sigma:1},StudentT:{mean:0,scale:1,df:2},Beta:{alpha:1,beta:1,mini:0,maxi:1}};
  function validate(s) {
    const errors=[],c=s.selected,o=s.options;
    Object.keys(choices).forEach(k=>{const r=reason(s,k,c[k]);if(r) errors.push(r);});
    for(const [key,label,lo,hi,int] of [["resolution","Resolution",1,100000,false],["tesc","Young-star age threshold",1,1e10,false],["n_t","Integration samples",100,100000,true],["nbins","SFH bin count",2,30,true],["lamMin","IR minimum wavelength",1,1e8,false],["breakWave","AGN break wavelength",1,1e8,false],["balmerTemp","Balmer temperature",1,1e7,false],["balmerTau","Balmer optical depth",0,100,false]]) {
      const v=Number(o[key]); if(!Number.isFinite(v)||v<lo||v>hi||(int&&!Number.isInteger(v))) errors.push(`${label}: use ${int?"an integer":"a number"} from ${lo} to ${hi}.`);
    }
    if(c.stellar==="emulator"&&!o.modelDir.trim()) errors.push("Enter the local emulator weights directory under Stellar model → Finer options.");
    if(["mbb","casey"].includes(c.emission)&&o.lambda0!==""&&!(Number(o.lambda0)>0)) errors.push("Opacity wavelength must be positive, or blank for optically thin dust.");
    for(const [enabled,path,ax,label] of [[c.emission==="table",o.dustTable,o.dustAxes,"Dust template"],[c.agn!=="none"&&o.torus==="table",o.torusTable,o.torusAxes,"Torus template"]]) if(enabled){
      if(!path.trim()) errors.push(`${label}: enter the local table path.`);
      try{axes(ax);}catch(e){errors.push(`${label}: ${e.message}`);}
    }
    if(c.agn!=="none"&&o.feii&&!o.feiiTable.trim()) errors.push("Fe II: enter the local template path.");
    if(c.nebular!=="none"&&o.nebularSource==="custom") {
      if(["lines","both"].includes(c.nebular)&&!o.nebLines.trim()) errors.push("Enter a nebular line table path.");
      if(["continuum","both"].includes(c.nebular)&&!o.nebCont.trim()) errors.push("Enter a nebular continuum table path.");
    }
    const seen=new Set();
    for(const g of parameters(s)) for(const p of g.rows){
      if(seen.has(p.name)) errors.push(`${p.name}: template axis conflicts with another parameter.`);
      seen.add(p.name);
      try{
        const init=values(p.init,p.n),v=[].concat(init);
        if(p.name==="zred"&&v.some(x=>x<0||x>15)) throw Error("Redshift must be between 0 and 15.");
        if(!p.fixed){
          const {type}=p.prior;
          const args=p.argsText!==undefined?JSON.parse(p.argsText):p.prior.args;
          if(!args||Array.isArray(args)||typeof args!=="object") throw Error("Prior arguments must be a JSON object.");
          if(!(type in priorDefaults)||type==="None") throw Error("Choose a prior for this free parameter.");
          const expected=Object.keys(priorDefaults[type]);
          if(Object.keys(args).length!==expected.length||expected.some(k=>!(k in args))) throw Error(`Prior arguments must be ${expected.join(", ")}.`);
          const a=Object.fromEntries(expected.map(k=>[k,[].concat(values(args[k],Array.isArray(args[k])?p.n:1))]));
          const at=(k,i)=>a[k]?.[a[k].length===1?0:i];
          for(let i=0;i<p.n;i++){
            if(a.mini&&!(at("mini",i)<at("maxi",i))) throw Error("Prior minimum must be smaller than maximum.");
            for(const k of ["sigma","scale","df","alpha","beta"]) if(a[k]&&!(at(k,i)>0)) throw Error(`${k} must be positive.`);
            if(type==="LogUniform"&&!(at("mini",i)>0)) throw Error("LogUniform needs a positive minimum.");
            if(type==="LogNormal"&&(!(at("mode",i)>0)||!(v[i]>0))) throw Error("LogNormal needs positive mode and init.");
            if(a.mini&&!(v[i]>=at("mini",i)&&v[i]<=at("maxi",i))) throw Error("Initial value lies outside the prior bounds.");
          }
        }
      }catch(e){errors.push(`${p.name}: ${e.message}`);}
    }
    return errors;
  }
  const py=x=>x===true?"True":x===false?"False":x===null?"None":typeof x==="string"?JSON.stringify(x):Array.isArray(x)?`[${x.map(py).join(", ")}]`:typeof x==="object"?`{${Object.entries(x).map(([k,v])=>`${py(k)}: ${py(v)}`).join(", ")}}`:String(x);
  function generate(s){
    const errors=validate(s);if(errors.length) return {errors,code:""};
    const c=s.selected,o=s.options,imports=new Set(["SpectralModel"]),pre=[],components=[];
    const call=(name,args="")=>{imports.add(name);return `${name}(${args})`;};
    const rows=parameters(s).flatMap(g=>g.rows),z=values(rows.find(p=>p.name==="zred").init);
    if(c.stellar==="ssp"){
      let sfh,basis="ssp";
      if(["continuity","dirichlet","binned"].includes(c.sfh)){
        sfh=call((c.sfh==="dirichlet"||(c.sfh==="binned"&&o.binMode==="dirichlet"))?"DirichletBins":"ContinuityBins",`nbins=${o.nbins}`);
        if(c.sfh==="binned"||o.binBasis==="ssp") sfh=call("BinnedSFH",`bins=${sfh}`);else basis="bins";
      }else sfh=call({delayed:"DelayedTauSFH",exponential:"ExponentialSFH",constant:"ConstantSFH",burst:"BurstSFH",double:"DoublePowerLawSFH",lognormal:"LogNormalSFH"}[c.sfh]);
      components.push(call("SSPStars",`basis=${py(basis)}, sfh=${sfh}, mass_param="logmass",\n        zinterp=${py(o.zinterp)}, max_resolution=${Number(o.resolution)}, t_esc_yr=${Number(o.tesc)},\n        n_t=${Number(o.n_t)}, auto_build=${py(o.autoBuild)}${basis==="bins"?`, zred=${py(z)}`:""}${o.table.trim()?`, table=${py(o.table.trim())}`:""}`));
    }else components.push(call("SpeculatorContinuum",`${py(o.modelDir.trim())}, intrinsic=True, mass_param="logmass", young_split=${py(o.youngSplit)}, max_resolution=${Number(o.resolution)}`));
    if(c.nebular!=="none"){
      if(o.nebularSource==="auto") pre.push(`neb = resolve_nebular(auto_build=${py(o.autoBuild)})`);
      if(["lines","both"].includes(c.nebular)) components.push(call("NebularLines",o.nebularSource==="shipped"?"":`table=${o.nebularSource==="auto"?'neb["lines"]':py(o.nebLines.trim())}`));
      if(["continuum","both"].includes(c.nebular)) components.push(call("NebularContinuum",o.nebularSource==="shipped"?"":`table=${o.nebularSource==="auto"?'neb["cont"]':py(o.nebCont.trim())}`));
    }
    if(!["none","torus"].includes(c.agn)){
      components.push(call("AGNDisk",`template=${py(c.agn)}, normalization=${py(o.diskNorm)}, amplitude=${py(o.amplitude)}, break_wave=${Number(o.breakWave)}`));
      if(o.narrow) components.push(call("AGNLines",`normalization=${py(o.narrowNorm)}`));
      if(o.broad) components.push(call("AGNBroadLines",`normalization=${py(o.broadNorm)}, baldwin=${py(o.baldwin)}`));
      if(o.balmer) components.push(call("AGNBalmerContinuum",`T_e=${Number(o.balmerTemp)}, tau_be=${Number(o.balmerTau)}`));
      if(o.feii) components.push(call("AGNFeII",`table=${py(o.feiiTable.trim())}`));
    }
    if(c.agn!=="none"&&o.torus!=="none") components.push(o.torus==="nenkova"?call("AGNTorus",`normalization=${py(o.torusNorm)}`):call("AGNTorusTable",`table=${py(o.torusTable.trim())}, normalization=${py(o.torusNorm)}, axis_params=${py(Object.fromEntries(axes(o.torusAxes).map(a=>[a.axis,a.name])))}`));
    if(c.attenuation!=="none"){
      const scr=[];
      // Constant screens remove disabled parameters from the model itself.
      if(!["young","both"].includes(o.screens)) scr.push(`"birth": ${call("Screen","0.0")}`);
      if(!["agn","both"].includes(o.screens)) scr.push(`"agn": ${call("Screen","0.0")}`);
      if(o.unobscured){
        const shapes={};
        if(["salim18","noll09","ccm89"].includes(c.attenuation)) shapes.bump="dust_bump";
        if(c.attenuation==="noll09"){shapes.lam0="dust_lam0";shapes.fwhm="dust_fwhm";}
        if(["ccm89","f99"].includes(c.attenuation)) shapes.R_V="dust_R_V";
        const idx=["kc13","salim18","noll09","power_law"].includes(c.attenuation)?'"dust_index"':"None";
        scr.push(`"diffuse": ${call("Screen",`"dust2", ${py(c.attenuation)}, index=${idx}, shape=${py(shapes)}, f_unobscured="f_unobscured"`)}`);
      }
      components.push(call("DustAttenuation",`${py(c.attenuation)}, birth=${py(o.birth)}, screens={${scr.join(", ")}}, line_tau_scale=${o.lineScale?"True":"None"}`));
    }
    if(c.emission!=="none"){
      const common=`energy=${py(o.energy)}, self_absorption=${py(o.selfAbsorption)}, lam_min=${Number(o.lamMin)}`;
      if(c.emission==="dl07") components.push(call("DustEmission",o.dustTable.trim()?`table=${py(o.dustTable.trim())}`:""));
      else if(["mbb","casey"].includes(c.emission)) components.push(call(c.emission==="mbb"?"ModifiedBlackbody":"Casey12",`lambda0=${o.lambda0===""?"None":Number(o.lambda0)}, ${common}`));
      else if(c.emission==="two") components.push(call("TwoComponentDust",`lam_min=${Number(o.lamMin)}${o.dustTable.trim()?`, table=${py(o.dustTable.trim())}`:""}`));
      else components.push(call("NDTemplateDust",`table=${py(o.dustTable.trim())}, params=${py(Object.fromEntries(axes(o.dustAxes).map(a=>[a.axis,a.name])))}, energy=${py(o.energy)}, self_absorption=${py(o.selfAbsorption)}`));
    }
    if(c.igm!=="none") components.push(call("IGMAbsorption"));
    const tied=o.tieGas&&(c.nebular!=="none"||c.stellar==="emulator");
    const code=["# Generated by the spaSED model builder.",...(s.preset!=="custom"?[`# ${presets[s.preset].label}: experimental UI restrictions, not code equivalence.`]:[]),"# Requires spaSED and local component data; paths refer to your machine.",`from spased.spectral import (\n    ${[...imports].join(",\n    ")},\n)`,"from spased.models.jax_scene_model import JaxSceneModel","from spased import priors"];
    if(c.nebular!=="none"&&o.nebularSource==="auto") code.push("from spased.spectral.builders.fsps import resolve_nebular");
    code.push("","","def build_model(grid):",'    """Return the spectral model, scene model, and initial free-parameter vector."""');
    pre.forEach(line=>code.push(`    ${line}`));
    code.push("    sm = SpectralModel([",...components.map(line=>`        ${line.replaceAll("\n","\n    ")},`),`    ]${tied?', param_ties={"gas_logz": "logzsol"}':""})`,"","    shared, spatial = sm.scene_configs({");
    for(const g of parameters(s)){
      code.push(`        # ${g.label}`);
      for(const p of g.rows){
        const fields=[`"spatial": ${py(p.spatial)}`,`"free": ${py(!p.fixed)}`,`"init": ${py(values(p.init,p.n))}`];
        if(!p.fixed) fields.push(`"prior": priors.${p.prior.type}(${Object.entries(p.prior.args).map(([k,v])=>`${k}=${py(v)}`).join(", ")})`);
        code.push(`        ${py(p.name)}: {${fields.join(", ")}},`);
      }
    }
    code.push("    })","","    # Replace spatial init values with maps and add spatial priors here.","    # See Starting values and Spatial priors in the user guide.","    model = JaxSceneModel(shared, spatial, grid)","    theta = model.theta.copy()  # Library-defined order and broadcasting.","    return sm, model, theta","","","# With your existing PixelGrid:","# sm, model, theta = build_model(grid)","# print(sm.describe())","# print(model.theta_labels())","");
    return {errors:[],code:code.join("\n")};
  }
  const api={choices,titles,presets,initialState,reason,reconcile,setPreset,catalog,parameters,validate,generate,values,priorDefaults,clone};
  if(typeof module!=="undefined"&&module.exports) module.exports=api;else root.SpasedBuilder=api;
})(typeof globalThis!=="undefined"?globalThis:this);
