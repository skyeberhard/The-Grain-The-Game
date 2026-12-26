const g=require('gl')(64,64,{createWebGL2Context:true}); console.log(!!g, g&&g.getParameter(g.VERSION), typeof g.drawBuffers, typeof g.createVertexArray)
