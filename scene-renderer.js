// WebGL renderer for the restaurant's orthographic, pixel-aligned view.
function createRestaurantRenderer(canvas) {
	const gl = canvas.getContext("webgl2", {alpha:false, antialias:false, stencil:false});
	if (!gl) return null;
	function compile(program, type, source) {
		const shader = gl.createShader(type);
		gl.shaderSource(shader, "#version 300 es\n" + source);
		gl.compileShader(shader);
		if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
		gl.attachShader(program, shader);
		gl.deleteShader(shader);
	}
	const vertexSource = `
		precision highp float;
		layout(location=0) in vec3 position;
		layout(location=1) in vec3 normal;
		layout(location=2) in vec3 color;
		layout(location=3) in vec2 uv;
		layout(location=4) in float flags;
		layout(location=5) in vec4 offsetScale;
		layout(location=6) in vec4 rotation;
		uniform vec4 camera;
		uniform bool worldSpace;
		uniform vec3 center;
		uniform vec2 projection, pixel;
		out vec2 texcoord;
		uniform vec3 gameLight, light;
		flat out vec3 tint, frontShade, backShade;
		vec3 bandShade(float d) {
			float band=floor(2.0*(.55+.45*max(0.0,d))+.5)*.5;
			return mix(vec3(.70,.72,.85),vec3(1),band);
		}
		flat out int mode;
		vec3 rotate(vec3 p, vec4 r) {
			vec2 xz = vec2(r.x*p.x+r.y*p.z, -r.y*p.x+r.x*p.z);
			return vec3(xz.x, r.z*p.y-r.w*xz.y, r.w*p.y+r.z*xz.y);
		}
		void main() {
			vec3 world = worldSpace ? position : rotate(position, rotation)*offsetScale.w + offsetScale.xyz;
			vec3 view = rotate(world-center,camera);
			gl_Position = vec4(view.xy*projection+pixel, -view.z/64.0, 1.0);
			vec3 worldNormal = worldSpace ? normal : rotate(normal,rotation);
			if ((int(flags) & 1)!=0) {
				float d=dot(worldNormal,gameLight);
				frontShade=bandShade(d);
				backShade=bandShade(-d);
			} else {
				vec3 n=rotate(worldNormal,camera);
				frontShade=vec3(.45+.55*max(dot(n.z<0.0 ? -n : n,light),0.0));
				backShade=frontShade;
			}
			#ifdef SOLID
			frontShade=floor(color*frontShade*255.0+.00001)/255.0;
			backShade=floor(color*backShade*255.0+.00001)/255.0;
			#endif
			tint=color; texcoord=vec2(uv.x,1.0-uv.y); mode=int(flags);
		}`;
	const fragmentSource = `
		precision highp float;
		flat in vec3 frontShade, backShade, tint;
		flat in int mode;
		in vec2 texcoord;
		uniform int height;
		uniform bool hasTexture;
		uniform sampler2D atlas;
		out vec4 result;
		void main() {
			#ifdef SOLID
			result=vec4(gl_FrontFacing ? frontShade : backShade,1);
			#else
			if ((mode & 2)!=0 && (int(gl_FragCoord.x)+3*(height-1-int(gl_FragCoord.y)))%6!=0) discard;
			vec3 shade=gl_FrontFacing ? frontShade : backShade;
			vec3 base=(mode & 4)!=0 && hasTexture ? texture(atlas,texcoord).rgb : tint;
			result=vec4(floor(base*shade*255.0+.00001)/255.0,1);
			#endif
		}`;
	function makeProgram(solid) {
		const program=gl.createProgram(), prefix=solid ? "#define SOLID\n" : "";
		compile(program,gl.VERTEX_SHADER,prefix+vertexSource);
		compile(program,gl.FRAGMENT_SHADER,prefix+fragmentSource);
		gl.linkProgram(program);
		if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
		const uniforms=Object.fromEntries(["worldSpace","camera","center","projection","pixel","gameLight","light","height","hasTexture"]
			.map(name=>[name,gl.getUniformLocation(program,name)]));
		return {program,uniforms};
	}
	const general=makeProgram(false), solid=makeProgram(true);
	gl.enable(gl.DEPTH_TEST);
	gl.disable(gl.DITHER);
	gl.clearColor(1,1,1,1);
	const meshes = new Map(), textures = new Map();
	// WebGL requires a complete sampler even for solid-color draws.
	function uploadTexture(width,height,bytes) {
		const texture=gl.createTexture();
		gl.bindTexture(gl.TEXTURE_2D,texture);
		for (const key of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D,key,gl.NEAREST);
		for (const key of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D,key,gl.CLAMP_TO_EDGE);
		gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,width,height,0,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
		return texture;
	}
	const white=uploadTexture(1,1,new Uint8Array([255,255,255,255]));
	const stride=12;
	function writeFace(model,fi,data,at) {
		const face=model.faces[fi], [a,b,c,q,mat]=face;
		const pos=model.verts;
		let normal=model.normals ? model.normals[model.faceNormal[fi]] : model.flatNormals?.[fi];
		const supplied=!!normal;
		if (!normal) {
			const u=pos[b].map((v,i)=>v-pos[a][i]), v=pos[c].map((x,i)=>x-pos[a][i]);
			normal=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
			const len=Math.hypot(...normal)||1;
			normal=normal.map(n=>n/len);
		}
		const kd=model.mats[mat], uv=model.fuv?.[fi];
		for (const tri of q<0 ? [[0,1,2]] : [[0,1,2],[0,2,3]]) {
			const textured=uv && tri.every(i=>uv[i]>=0);
			for (const i of tri) {
				data.set(pos[face[i]],at); data.set(normal,at+3);
				data.set(kd.slice(0,3),at+6);
				if (textured) data.set(model.uvs[uv[i]],at+9);
				data[at+11]=Number(supplied)+(kd.length===4?2:0)+(textured?4:0);
				at+=stride;
			}
		}
		return at;
	}
	function makeMesh(model,cullY) {
		const data=new Float32Array(model.faces.length*6*stride);
		let end=0,jointsOffset=0;
		for (let fi=0;fi<model.faces.length;fi++) {
			const [a,b,c,d]=model.faces[fi];
			if (fi===model.jointsFace) jointsOffset=end;
			if (cullY!=null && [a,b,c,d].every(i=>i<0 || model.verts[i][1]>=cullY)) continue;
			end=writeFace(model,fi,data,end);
		}
		const mesh = uploadVertices(data.subarray(0,end), !!model.updateJoints);
		mesh.jointsOffset = jointsOffset;
		mesh.joints = model.updateJoints ? data.subarray(jointsOffset,end) : null;
		return mesh;
	}
	// Share identical corners so indexed triangles reuse transformed vertices.
	// Compare every attribute to preserve hard normals, UV seams and materials.
	function indexVertices(data) {
		const count=data.length/stride;
		const indices=new Uint32Array(count);
		const words=new Uint32Array(data.buffer,data.byteOffset,data.length);
		const slots=new Uint32Array(2**Math.ceil(Math.log2(Math.max(2,count*2))));
		const mask=slots.length-1;
		let unique=0;
		for (let i=0;i<count;i++) {
			const src=i*stride;
			let hash=2166136261;
			for (let j=0;j<stride;j++) hash=Math.imul(hash^words[src+j],16777619);
			let slot=(hash^(hash>>>16))&mask;
			while (slots[slot]) {
				const start=(slots[slot]-1)*stride;
				let j=0;
				while (j<stride && words[start+j]===words[src+j]) j++;
				if (j===stride) break;
				slot=(slot+1)&mask;
			}
			if (!slots[slot]) {
				words.copyWithin(unique*stride,src,src+stride);
				slots[slot]=++unique;
			}
			indices[i]=slots[slot]-1;
		}
		return {vertices:data.subarray(0,unique*stride),indices};
	}
	function uploadVertices(data,dynamic,signs=null) {
		const vao=gl.createVertexArray(), vertices=gl.createBuffer(), transforms=gl.createBuffer();
		gl.bindVertexArray(vao);
		gl.bindBuffer(gl.ARRAY_BUFFER,vertices);
		const indexed=dynamic ? null : indexVertices(data);
		gl.bufferData(gl.ARRAY_BUFFER,indexed ? indexed.vertices : data,dynamic?gl.DYNAMIC_DRAW:gl.STATIC_DRAW);
		const mesh={vao,vertices,transforms,count:data.length/stride,previous:null};
		let elements=null;
		if (indexed) {
			if (signs) groupDirections(mesh,indexed.vertices,indexed.indices,signs);
			elements=gl.createBuffer();
			gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,elements);
			gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indexed.indices,gl.STATIC_DRAW);
		}
		function attribute(loc,size,width,start) {
			gl.enableVertexAttribArray(loc);
			gl.vertexAttribPointer(loc,size,gl.FLOAT,false,width*4,start*4);
		}
		attribute(0,3,stride,0); attribute(1,3,stride,3); attribute(2,3,stride,6);
		attribute(3,2,stride,9); attribute(4,1,stride,11);
		gl.bindBuffer(gl.ARRAY_BUFFER,transforms);
		attribute(5,4,8,0); attribute(6,4,8,4);
		gl.vertexAttribDivisor(5,1); gl.vertexAttribDivisor(6,1);
		mesh.elements=elements;
		return mesh;
	}
	function releaseMesh(mesh) {
		gl.deleteVertexArray(mesh.vao);
		gl.deleteBuffer(mesh.vertices);
		gl.deleteBuffer(mesh.transforms);
		if (mesh.elements) gl.deleteBuffer(mesh.elements);
	}
	// Bake immobile furniture into one draw per texture. A camera change only
	// updates the projection uniforms. Keep the CPU scene as the placement authority.
	let fixedLayout = [], fixedBatches = [];
	function samePlacement(it,old) {
		return old && it.model===old.model && it.mi===old.mi && it.s===old.s &&
			it.ry===old.ry && it.rx===old.rx && it.cullY===old.cullY &&
			it.o.every((v,i)=>v===old.o[i]);
	}
	// Only a closed, consistently wound opaque shell can hide its far side.
	// Open panels, cutaway rooms and patterned glass stay double-sided.
	const shellCache=new WeakMap();
	function shellSigns(model) {
		if (shellCache.has(model)) return shellCache.get(model);
		// Authored winding survives removal of faces enclosed by another opaque part.
		if (model.solidWinding===1 || model.solidWinding===-1) {
			const signs=new Int8Array(model.faces.length).fill(model.solidWinding);
			shellCache.set(model,signs);
			return signs;
		}
		const faces=model.faces, edges=new Map(), neighbours=faces.map(()=>[]);
		const valid=faces.map(face=>model.mats[face[4]].length===3);
		for (let i=0;i<faces.length;i++) {
			const face=faces[i], n=face[3]<0?3:4;
			for (let j=0;j<n;j++) {
				const a=face[j], b=face[(j+1)%n], key=Math.min(a,b)*model.verts.length+Math.max(a,b);
				if (!edges.has(key)) edges.set(key,[]);
				edges.get(key).push({i,forward:a<b});
			}
		}
		for (const edge of edges.values()) {
			const paired=edge.length===2 && edge[0].forward!==edge[1].forward;
			for (const face of edge) {
				if (!paired) valid[face.i]=false;
				for (const other of edge) if (face.i!==other.i) neighbours[face.i].push(other.i);
			}
		}
		const signs=new Int8Array(faces.length), visited=new Uint8Array(faces.length);
		for (let i=0;i<faces.length;i++) {
			if (visited[i]) continue;
			let closed=true, volume=0;
			const group=[i];
			visited[i]=1;
			for (let j=0;j<group.length;j++) {
				const id=group[j], f=faces[id], a=model.verts[f[0]];
				closed=closed && valid[id];
				for (let k=1;k<(f[3]<0?2:3);k++) {
					const b=model.verts[f[k]], c=model.verts[f[k+1]];
					volume+=a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]);
				}
				for (const next of neighbours[id]) if (!visited[next]) { visited[next]=1; group.push(next); }
			}
			if (closed && Math.abs(volume)>1e-10) for (const id of group) signs[id]=Math.sign(volume);
		}
		shellCache.set(model,signs);
		return signs;
	}

	// Split the index buffer by outward direction. A whole range can be skipped
	// when the viewing direction puts even its least-aligned triangle behind it.
	function groupDirections(mesh,data,indices,signs) {
		const groups=new Map();
		for (let i=0;i<indices.length;i+=3) {
			let key=0, direction=null;
			const sign=signs[i/3];
			if (sign) {
				const a=indices[i]*stride,b=indices[i+1]*stride,c=indices[i+2]*stride;
				const x=data[b]-data[a],y=data[b+1]-data[a+1],z=data[b+2]-data[a+2];
				const u=data[c]-data[a],v=data[c+1]-data[a+1],w=data[c+2]-data[a+2];
				const nx=y*w-z*v,ny=z*u-x*w,nz=x*v-y*u, len=Math.hypot(nx,ny,nz);
				if (len>1e-12) {
					direction=[nx*sign/len,ny*sign/len,nz*sign/len];
					const cell=direction.map(n=>Math.round(n*2)+2);
					key=1+cell[0]+5*cell[1]+25*cell[2];
				}
			}
			const opaque=(data[indices[i]*stride+11]&6)===0;
			if (!opaque) key+=128;
			if (!groups.has(key)) groups.set(key,{axis:direction,opaque,spread:0,items:[]});
			const g=groups.get(key);
			if (direction) g.spread=Math.max(g.spread,Math.hypot(...direction.map((n,j)=>n-g.axis[j])));
			g.items.push(indices[i],indices[i+1],indices[i+2]);
		}
		mesh.ranges=[];
		// A near-plane cut can expose the inside of an otherwise closed object.
		mesh.bound=0;
		for (let i=0;i<data.length;i+=stride) {
			mesh.bound=Math.max(mesh.bound,data[i]**2+data[i+1]**2+data[i+2]**2);
		}
		mesh.bound=Math.sqrt(mesh.bound);
		let start=0;
		for (const {axis,opaque,spread,items} of groups.values()) {
			indices.set(items,start);
			mesh.ranges.push({axis,opaque,spread,start,count:items.length});
			start+=items.length;
		}
	}

	function updateFixed(items) {
		if (items.length===fixedLayout.length && items.every((it,i)=>samePlacement(it,fixedLayout[i]))) return;
		for (const {mesh} of fixedBatches) releaseMesh(mesh);
		fixedLayout=items.map(it=>({...it,o:it.o.slice()}));
		const byTexture=new Map();
		for (const it of items) {
			const source=it.model || !DATA.models[it.mi].tex ? -1 : it.mi;
			if (!byTexture.has(source)) byTexture.set(source,[]);
			byTexture.get(source).push(it);
		}
		fixedBatches=[];
		for (const [source,group] of byTexture) {
			const faces=group.reduce((n,it)=>n+(it.model||DATA.models[it.mi]).faces.length,0);
			const data=new Float32Array(faces*6*stride);
			const signs=[];
			let end=0;
			for (const it of group) {
				const model=it.model || DATA.models[it.mi];
				const shell=it.cullY==null && (it.s??1)>0 ? shellSigns(model) : null;
				const start=end, cy=Math.cos(it.ry||0),sy=Math.sin(it.ry||0);
				const cx=Math.cos(it.rx||0),sx=Math.sin(it.rx||0);
				for (let fi=0;fi<model.faces.length;fi++) {
					const f=model.faces[fi];
					if (it.cullY!=null && f.slice(0,4).every(i=>i<0||model.verts[i][1]>=it.cullY)) continue;
					end=writeFace(model,fi,data,end);
					const sign=shell?.[fi] || 0;
					signs.push(sign);
					if (f[3]>=0) signs.push(sign);
				}
				const scale=it.s||1;
				for (let k=start;k<end;k+=stride) {
					for (let offset=0;offset<=3;offset+=3) {
						const j=k+offset, x=data[j],y=data[j+1],z=data[j+2],zz=-sy*x+cy*z;
						data[j]=cy*x+sy*z; data[j+1]=cx*y-sx*zz; data[j+2]=sx*y+cx*zz;
					}
					for (let j=0;j<3;j++) data[k+j]=data[k+j]*scale+it.o[j];
				}
			}
			const mesh=uploadVertices(data.subarray(0,end),false,signs);
			gl.bindBuffer(gl.ARRAY_BUFFER,mesh.transforms);
			gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([0,0,0,1,1,0,1,0]),gl.STATIC_DRAW);
			fixedBatches.push({source,mesh});
		}
	}
	function render(inst, c, scale, camera, light, gameLight) {
		const w=canvas.width,h=canvas.height;
		gl.viewport(0,0,w,h);
		gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
		let uniforms;
		function use(shader) {
			gl.useProgram(shader.program);
			uniforms=shader.uniforms;
			gl.uniform4fv(uniforms.camera,camera); gl.uniform3fv(uniforms.center,c);
			gl.uniform2f(uniforms.projection,2*scale/w,2*scale/h);
			gl.uniform2f(uniforms.pixel,1/w,-1/h); // CPU samples integer pixel locations.
			gl.uniform1i(uniforms.height,h);
			gl.uniform3fv(uniforms.light,light); gl.uniform3fv(uniforms.gameLight,gameLight);
		}
		const groups=new Map(), fixed=[];
		for (const it of inst) {
			if (!it.moving) { fixed.push(it); continue; }
			const model=it.model || DATA.models[it.mi];
			if (!groups.has(model)) groups.set(model,[]);
			groups.get(model).push(it);
		}
		for (const [model,mesh] of meshes) {
			if (groups.has(model)) continue;
			releaseMesh(mesh);
			meshes.delete(model);
		}
		const usedTextures=new Set();
		function bindTexture(source) {
			if (source) {
				usedTextures.add(source);
				if (!textures.has(source)) textures.set(source,uploadTexture(source.w,source.h,new Uint8Array(source.px.buffer)));
			}
			gl.bindTexture(gl.TEXTURE_2D,source ? textures.get(source) : white);
			gl.uniform1i(uniforms.hasTexture,source?1:0);
		}
		updateFixed(fixed);
		const dx=-camera[1]*camera[2], dy=camera[3], dz=camera[0]*camera[2];
		for (const shader of [solid,general]) {
			use(shader);
			gl.uniform1i(uniforms.worldSpace,1);
			for (const {source,mesh} of fixedBatches) {
				if (shader===general) bindTexture(texes[source]);
				gl.bindVertexArray(mesh.vao);
				const canCull=mesh.bound-(c[0]*dx+c[1]*dy+c[2]*dz)<64;
				let first=0, length=0;
				for (const {axis,opaque,spread,start,count} of mesh.ranges) {
					if (opaque!==(shader===solid)) continue;
					if (canCull && axis && axis[0]*dx+axis[1]*dy+axis[2]*dz < -spread-1e-5) continue;
					if (first+length!==start) {
						if (length) gl.drawElements(gl.TRIANGLES,length,gl.UNSIGNED_INT,first*4);
						first=start;
						length=0;
					}
					length+=count;
				}
				if (length) gl.drawElements(gl.TRIANGLES,length,gl.UNSIGNED_INT,first*4);
			}
		}
		gl.uniform1i(uniforms.worldSpace,0);
		for (const [model,items] of groups) {
			if (!meshes.has(model)) meshes.set(model,makeMesh(model,items[0].cullY));
			const mesh=meshes.get(model);
			gl.bindVertexArray(mesh.vao);
			if (mesh.joints) {
				let at=0;
				for (let fi=model.jointsFace;fi<model.faces.length;fi++) at=writeFace(model,fi,mesh.joints,at);
				gl.bindBuffer(gl.ARRAY_BUFFER,mesh.vertices);
				gl.bufferSubData(gl.ARRAY_BUFFER,mesh.jointsOffset*4,mesh.joints);
			}
			const size=items.length*8;
			const resize=mesh.previous?.length!==size;
			const values=resize ? new Float32Array(size) : mesh.previous;
			let dirty=resize;
			for (let i=0;i<items.length;i++) {
				const {o,s=1,ry=0,rx=0}=items[i];
				const transform=[...o,s,Math.cos(ry),Math.sin(ry),Math.cos(rx),Math.sin(rx)];
				for (let j=0;j<8;j++) {
					const value=Math.fround(transform[j]), k=i*8+j;
					if (value!==values[k]) { values[k]=value; dirty=true; }
				}
			}
			if (dirty) {
				gl.bindBuffer(gl.ARRAY_BUFFER,mesh.transforms);
				if (resize) gl.bufferData(gl.ARRAY_BUFFER,values,gl.DYNAMIC_DRAW);
				else gl.bufferSubData(gl.ARRAY_BUFFER,0,values);
				mesh.previous=values;
			}
			const source=!items[0].model && texes[items[0].mi];
			bindTexture(source);
			if (mesh.elements) gl.drawElementsInstanced(gl.TRIANGLES,mesh.count,gl.UNSIGNED_INT,0,items.length);
			else gl.drawArraysInstanced(gl.TRIANGLES,0,mesh.count,items.length);
		}
		for (const [source,texture] of textures) if (!usedTextures.has(source)) {
			gl.deleteTexture(texture); textures.delete(source);
		}
	}
	return render;
}
