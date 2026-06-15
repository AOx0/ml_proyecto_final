// The project function defines how your document looks.
// It takes your content and some metadata and formats it.
// Go ahead and customize it to your liking!
#let project(title: "", authors: (), date: none, body) = {

  // Set the document's basic properties.
  set document(author: authors.map(a => a.name), title: title)
  set page(numbering: "1", number-align: center, margin: 5em)

  // Save heading and body font families in variables.
  let body-font = "Libertinus Serif"
  let sans-font = "Inria Sans"

  // Set body font family.
  set text(font: body-font, lang: "es")

  // Set paragraph spacing.
  set par(spacing: 1.2em)

  show heading: set text(font: sans-font)
  set heading(numbering: "1.1")
  set par(leading: 0.75em)

  v(1fr)

  // Title row.
  align(center)[
    #block(text(font: sans-font, weight: 700, 1.75em, title))
    #v(1.5em)
    #text(size: 1.3em, [Universidad Panamericana])

    #v(3.2em)
    #date
  ]
  align(center,
  image("UP.png",  width: 55%)
  )

  show table: set text(font: "Inria Sans", size: 10pt)
  show table: set par(justify: false)

  // Author information.
  pad(
    top: 0.8em,
    bottom: 0.8em,
    x: 2em,
    grid(
      columns: (1fr),
      gutter: 1em,
      ..authors.map(author => align(center)[
        *#author.name* \  
        #author.email
      ]), 
    ),
  )

  v(1fr) 

  pagebreak()
  outline(indent: auto)

  // Main body.
  set par(justify: true)

  body
}
