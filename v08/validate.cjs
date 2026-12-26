const src=require('fs').readFileSync('FlexStudy08.html','utf8').split('<script>')[1].split('</script>')[0]
const els={},make=()=>({children:[],setAttribute(){},appendChild(x){this.children.push(x)}})
global.document={getElementById(k){return els[k]??=make()},createElement:make}
document.getElementById('f').value=95
document.getElementById('m').value='t'
eval(src+`
for(let i=0;i<5;i++){
 $('buttons').children[i].onclick()
 $('taut').checked=true;draw()
 console.log($('min').textContent)
 $('jump').onclick()
 for(let j=60;j<=140;j++)for(let v of ['t','c','s','u']){
  $('f').value=j;$('m').value=v;$('zoom').checked=j>=85&&j<=115;draw()
  if(/NaN|undefined|Infinity/.test($('chart').innerHTML+$('shape').innerHTML))throw 'bad'
 }
}
`)
